"""HTTP API and web UI."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import (
    APIRouter,
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
)
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import __version__
from .config import Settings
from .engine import (
    MAX_QUERY_LENGTH,
    InvalidInputError,
    ModelMismatchError,
    NewImage,
    SearchEngine,
    SearchHit,
    build_engine,
)
from .images import CropBox, InvalidImageError
from .store import ImageRecord

STATIC_DIR = Path(__file__).parent / "static"


# -- response models ------------------------------------------------------------------------


class ImageOut(BaseModel):
    id: int
    url: str
    title: str | None
    original_name: str | None
    source_url: str | None
    tags: list[str]
    width: int
    height: int
    created_at: str

    @classmethod
    def from_record(cls, record: ImageRecord) -> ImageOut:
        return cls(
            id=record.id,
            url=f"/files/{record.filename}",
            title=record.title,
            original_name=record.original_name,
            source_url=record.source_url,
            tags=record.tags,
            width=record.width,
            height=record.height,
            created_at=record.created_at,
        )


class SearchHitOut(BaseModel):
    image: ImageOut
    score: float


class LabelOut(BaseModel):
    label: str
    score: float


class ImageSearchOut(BaseModel):
    labels: list[LabelOut]
    results: list[SearchHitOut]


class SearchResultsOut(BaseModel):
    results: list[SearchHitOut]


class AddImageOut(BaseModel):
    image: ImageOut
    created: bool


class ImageListOut(BaseModel):
    total: int
    items: list[ImageOut]


class HealthOut(BaseModel):
    status: str
    version: str
    model: str
    images: int


# -- dependencies & helpers -----------------------------------------------------------------


def get_engine(request: Request) -> SearchEngine:
    return request.app.state.engine


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


EngineDep = Annotated[SearchEngine, Depends(get_engine)]
SettingsDep = Annotated[Settings, Depends(get_settings)]


def _read_upload(upload: UploadFile, max_bytes: int) -> bytes:
    data = upload.file.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise HTTPException(status_code=413, detail=f"file is larger than {max_bytes} bytes")
    return data


def _hits_out(hits: list[SearchHit]) -> list[SearchHitOut]:
    return [SearchHitOut(image=ImageOut.from_record(h.record), score=h.score) for h in hits]


def _resolve_k(k: int | None, settings: Settings) -> int:
    return settings.default_top_k if k is None else k


# -- routes ---------------------------------------------------------------------------------

router = APIRouter(prefix="/api")


@router.get("/health", response_model=HealthOut)
def health(engine: EngineDep) -> HealthOut:
    return HealthOut(status="ok", version=__version__, model=engine.model_id, images=engine.count())


@router.post("/search/image", response_model=ImageSearchOut)
def search_by_image(
    engine: EngineDep,
    settings: SettingsDep,
    file: Annotated[UploadFile, File(description="The query image")],
    k: Annotated[int | None, Form(ge=1)] = None,
    crop_x: Annotated[float | None, Form(ge=0, le=1)] = None,
    crop_y: Annotated[float | None, Form(ge=0, le=1)] = None,
    crop_w: Annotated[float | None, Form(gt=0, le=1)] = None,
    crop_h: Annotated[float | None, Form(gt=0, le=1)] = None,
) -> ImageSearchOut:
    """Search by image. Optionally restrict the query to a region given in 0..1 coordinates."""
    crop_values = (crop_x, crop_y, crop_w, crop_h)
    region = None
    if any(v is not None for v in crop_values):
        if any(v is None for v in crop_values):
            raise HTTPException(422, "crop_x, crop_y, crop_w and crop_h must be given together")
        region = CropBox(crop_x, crop_y, crop_w, crop_h)  # type: ignore[arg-type]

    data = _read_upload(file, settings.max_upload_bytes)
    result = engine.search_by_image(data, _resolve_k(k, settings), region)
    return ImageSearchOut(
        labels=[LabelOut(label=lbl.label, score=lbl.score) for lbl in result.labels],
        results=_hits_out(result.hits),
    )


@router.get("/search/text", response_model=SearchResultsOut)
def search_by_text(
    engine: EngineDep,
    settings: SettingsDep,
    q: Annotated[str, Query(min_length=1, max_length=MAX_QUERY_LENGTH)],
    k: Annotated[int | None, Query(ge=1)] = None,
) -> SearchResultsOut:
    """Search the catalog with a natural-language description."""
    return SearchResultsOut(results=_hits_out(engine.search_by_text(q, _resolve_k(k, settings))))


@router.post("/images", response_model=AddImageOut, status_code=201)
def add_image(
    response: Response,
    engine: EngineDep,
    settings: SettingsDep,
    file: Annotated[UploadFile, File(description="The image to index")],
    title: Annotated[str | None, Form()] = None,
    source_url: Annotated[str | None, Form(description="Product or source page URL")] = None,
    tags: Annotated[str | None, Form(description="Comma-separated tags")] = None,
) -> AddImageOut:
    """Add an image to the catalog. Re-uploading identical bytes returns the existing entry."""
    data = _read_upload(file, settings.max_upload_bytes)
    result = engine.add_image(
        NewImage(
            data=data,
            original_name=file.filename,
            title=title,
            source_url=source_url,
            tags=[t for t in (tags or "").split(",") if t.strip()],
        )
    )
    if result.error is not None or result.record is None:
        raise HTTPException(422, result.error or "image could not be added")
    if not result.created:
        response.status_code = 200
    return AddImageOut(image=ImageOut.from_record(result.record), created=result.created)


@router.get("/images", response_model=ImageListOut)
def list_images(
    engine: EngineDep,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> ImageListOut:
    return ImageListOut(
        total=engine.count(),
        items=[ImageOut.from_record(r) for r in engine.list(offset, limit)],
    )


@router.get("/images/{image_id}", response_model=ImageOut)
def get_image(image_id: int, engine: EngineDep) -> ImageOut:
    record = engine.get(image_id)
    if record is None:
        raise HTTPException(404, "image not found")
    return ImageOut.from_record(record)


@router.get("/images/{image_id}/similar", response_model=SearchResultsOut)
def similar_images(
    image_id: int,
    engine: EngineDep,
    settings: SettingsDep,
    k: Annotated[int | None, Query(ge=1)] = None,
) -> SearchResultsOut:
    """Visually similar images to one already in the catalog."""
    hits = engine.similar_to(image_id, _resolve_k(k, settings))
    if hits is None:
        raise HTTPException(404, "image not found")
    return SearchResultsOut(results=_hits_out(hits))


@router.delete("/images/{image_id}", status_code=204)
def delete_image(image_id: int, engine: EngineDep) -> Response:
    if not engine.delete(image_id):
        raise HTTPException(404, "image not found")
    return Response(status_code=204)


# -- application ----------------------------------------------------------------------------


def create_app(
    settings: Settings | None = None,
    engine_factory: Callable[[Settings], SearchEngine] = build_engine,
) -> FastAPI:
    """Build the app. The engine (and model) load once at startup, in a worker thread."""
    settings = settings or Settings()
    settings.images_dir.mkdir(parents=True, exist_ok=True)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        engine = await run_in_threadpool(engine_factory, settings)
        app.state.engine = engine
        try:
            yield
        finally:
            engine.close()

    app = FastAPI(title="Image Search Engine", version=__version__, lifespan=lifespan)
    app.state.settings = settings

    @app.exception_handler(InvalidImageError)
    @app.exception_handler(InvalidInputError)
    async def _invalid_input(_: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.exception_handler(ModelMismatchError)
    async def _model_mismatch(_: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.middleware("http")
    async def _security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        return response

    app.include_router(router)
    app.mount("/files", StaticFiles(directory=settings.images_dir), name="files")
    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="ui")
    return app
