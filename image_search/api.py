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
from .images import CropBox, InvalidImageError, crop, decode_image
from .store import ImageRecord
from .web_search import LensWebSearch, Price, WebMatch, WebSearchError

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


class PriceOut(BaseModel):
    value: str
    amount: float | None
    currency: str | None


class WebMatchOut(BaseModel):
    title: str
    link: str
    source: str | None
    source_icon: str | None
    thumbnail: str | None
    price: PriceOut | None
    in_stock: bool | None
    rating: float | None
    reviews: int | None

    @classmethod
    def from_match(cls, match: WebMatch) -> WebMatchOut:
        price: Price | None = match.price
        return cls(
            title=match.title,
            link=match.link,
            source=match.source,
            source_icon=match.source_icon,
            thumbnail=match.thumbnail,
            price=None
            if price is None
            else PriceOut(value=price.value, amount=price.amount, currency=price.currency),
            in_stock=match.in_stock,
            rating=match.rating,
            reviews=match.reviews,
        )


class RelatedSearchOut(BaseModel):
    query: str
    link: str | None
    thumbnail: str | None


class WebSearchOut(BaseModel):
    products: list[WebMatchOut]
    """Listings with a price: where to buy what the image shows."""
    pages: list[WebMatchOut]
    """Other web pages with visually matching images."""
    related: list[RelatedSearchOut]
    google_lens_url: str | None


class HealthOut(BaseModel):
    status: str
    version: str
    model: str
    images: int
    web_search: bool


# -- dependencies & helpers -----------------------------------------------------------------


def get_engine(request: Request) -> SearchEngine:
    return request.app.state.engine


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_web_search(request: Request) -> LensWebSearch | None:
    return request.app.state.web


EngineDep = Annotated[SearchEngine, Depends(get_engine)]
SettingsDep = Annotated[Settings, Depends(get_settings)]
WebSearchDep = Annotated[LensWebSearch | None, Depends(get_web_search)]


def _read_upload(upload: UploadFile, max_bytes: int) -> bytes:
    data = upload.file.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise HTTPException(status_code=413, detail=f"file is larger than {max_bytes} bytes")
    return data


def _hits_out(hits: list[SearchHit]) -> list[SearchHitOut]:
    return [SearchHitOut(image=ImageOut.from_record(h.record), score=h.score) for h in hits]


def _resolve_k(k: int | None, settings: Settings) -> int:
    return settings.default_top_k if k is None else k


def _region(*values: float | None) -> CropBox | None:
    if all(v is None for v in values):
        return None
    if any(v is None for v in values):
        raise HTTPException(422, "crop_x, crop_y, crop_w and crop_h must be given together")
    return CropBox(*values)  # type: ignore[arg-type]


CropX = Annotated[float | None, Form(ge=0, le=1)]
CropY = Annotated[float | None, Form(ge=0, le=1)]
CropW = Annotated[float | None, Form(gt=0, le=1)]
CropH = Annotated[float | None, Form(gt=0, le=1)]


# -- routes ---------------------------------------------------------------------------------

router = APIRouter(prefix="/api")


@router.get("/health", response_model=HealthOut)
def health(engine: EngineDep, web: WebSearchDep) -> HealthOut:
    return HealthOut(
        status="ok",
        version=__version__,
        model=engine.model_id,
        images=engine.count(),
        web_search=web is not None,
    )


@router.post("/search/image", response_model=ImageSearchOut)
def search_by_image(
    engine: EngineDep,
    settings: SettingsDep,
    file: Annotated[UploadFile, File(description="The query image")],
    k: Annotated[int | None, Form(ge=1)] = None,
    crop_x: CropX = None,
    crop_y: CropY = None,
    crop_w: CropW = None,
    crop_h: CropH = None,
) -> ImageSearchOut:
    """Search by image. Optionally restrict the query to a region given in 0..1 coordinates."""
    region = _region(crop_x, crop_y, crop_w, crop_h)
    data = _read_upload(file, settings.max_upload_bytes)
    result = engine.search_by_image(data, _resolve_k(k, settings), region)
    return ImageSearchOut(
        labels=[LabelOut(label=lbl.label, score=lbl.score) for lbl in result.labels],
        results=_hits_out(result.hits),
    )


@router.post("/search/web", response_model=WebSearchOut)
def search_web(
    web: WebSearchDep,
    settings: SettingsDep,
    file: Annotated[UploadFile, File(description="The query image")],
    crop_x: CropX = None,
    crop_y: CropY = None,
    crop_w: CropW = None,
    crop_h: CropH = None,
) -> WebSearchOut:
    """Search the web with Google Lens: matching pages, related searches and where to buy.

    The query image (or region) is sent to SerpApi and Google. Identical queries within an
    hour are answered from a local cache and not billed again.
    """
    if web is None:
        raise HTTPException(503, "web search is not configured: set IMAGE_SEARCH_SERPAPI_API_KEY")
    region = _region(crop_x, crop_y, crop_w, crop_h)
    data = _read_upload(file, settings.max_upload_bytes)
    decoded = decode_image(data, settings.max_image_pixels)
    query = decoded.image if region is None else crop(decoded.image, region)
    cache_key = decoded.sha256
    if region is not None:
        cache_key += f":{region.x:.4f},{region.y:.4f},{region.width:.4f},{region.height:.4f}"
    try:
        result = web.search(query, cache_key)
    except WebSearchError as exc:
        raise HTTPException(502, str(exc)) from exc
    return WebSearchOut(
        products=[WebMatchOut.from_match(m) for m in result.products],
        pages=[WebMatchOut.from_match(m) for m in result.pages],
        related=[
            RelatedSearchOut(query=r.query, link=r.link, thumbnail=r.thumbnail)
            for r in result.related
        ],
        google_lens_url=result.google_lens_url,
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


def build_web_search(settings: Settings) -> LensWebSearch | None:
    """The Google Lens web search client, or ``None`` when no SerpApi key is configured."""
    if settings.serpapi_api_key is None or not settings.serpapi_api_key.get_secret_value():
        return None
    return LensWebSearch(
        settings.serpapi_api_key.get_secret_value(),
        language=settings.web_language,
        country=settings.web_country,
        timeout=settings.web_timeout_seconds,
    )


def create_app(
    settings: Settings | None = None,
    engine_factory: Callable[[Settings], SearchEngine] = build_engine,
    web_search_factory: Callable[[Settings], LensWebSearch | None] = build_web_search,
) -> FastAPI:
    """Build the app. The engine (and model) load once at startup, in a worker thread."""
    settings = settings or Settings()
    settings.images_dir.mkdir(parents=True, exist_ok=True)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        engine = await run_in_threadpool(engine_factory, settings)
        app.state.engine = engine
        app.state.web = web_search_factory(settings)
        try:
            yield
        finally:
            engine.close()
            if app.state.web is not None:
                app.state.web.close()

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
