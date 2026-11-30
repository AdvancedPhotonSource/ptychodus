"""Shared fixtures for ptychodus.webapp tests."""

from __future__ import annotations

from sqlalchemy.ext.asyncio import AsyncEngine

from collections.abc import AsyncIterator, Callable
from pathlib import Path
from uuid import UUID

import pytest
import pytest_asyncio
from fastmcp import FastMCP
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from ptychodus.webapp.db.session import SessionProvider, create_engine, create_schema
from ptychodus.webapp.mcp_server import create_mcp_server
from ptychodus.webapp.rendering.offload import RenderRunner
from ptychodus.webapp.service.resources import ResourceService
from ptychodus.api.storage import StorageLayout
from webapp_storage_fixtures import (
    campaign_seeder,
    create_storage_root,
    diffraction_seeder,
    fluorescence_seeder,
    open_app_client,
    product_seeder,
)


@pytest.fixture
def tmp_storage_root(tmp_path: Path) -> Path:
    return create_storage_root(tmp_path)


@pytest.fixture
def layout(tmp_storage_root: Path) -> StorageLayout:
    return StorageLayout(tmp_storage_root)


@pytest_asyncio.fixture
async def db_engine() -> AsyncIterator:
    engine = create_engine('sqlite+aiosqlite:///:memory:')
    await create_schema(engine)
    try:
        yield engine
    finally:
        await engine.dispose()


@pytest_asyncio.fixture
async def session_provider(db_engine: AsyncEngine) -> AsyncIterator[SessionProvider]:
    yield SessionProvider(db_engine)


@pytest_asyncio.fixture
async def db_session(session_provider: SessionProvider) -> AsyncIterator[AsyncSession]:
    async with session_provider.session_factory() as session:
        yield session


@pytest.fixture
def seed_campaign(tmp_storage_root: Path) -> Callable[..., UUID]:
    return campaign_seeder(tmp_storage_root)


@pytest.fixture
def seed_diffraction(tmp_storage_root: Path) -> Callable[..., UUID]:
    return diffraction_seeder(tmp_storage_root)


@pytest.fixture
def seed_product(tmp_storage_root: Path) -> Callable[..., UUID]:
    return product_seeder(tmp_storage_root)


@pytest.fixture
def seed_fluorescence(tmp_storage_root: Path) -> Callable[..., UUID]:
    return fluorescence_seeder(tmp_storage_root)


# --------------------------------------------------------------------------------------
# MCP server and FastAPI client fixtures
# --------------------------------------------------------------------------------------


@pytest.fixture
def service(session_provider: SessionProvider, layout: StorageLayout) -> ResourceService:
    return ResourceService(session_provider, layout, RenderRunner(4))


@pytest.fixture
def bound_mcp(service: ResourceService) -> FastMCP:
    return create_mcp_server(service)


@pytest_asyncio.fixture
async def app_client(
    tmp_storage_root: Path,
    session_provider: SessionProvider,
    service: ResourceService,
) -> AsyncIterator[AsyncClient]:
    async with open_app_client(tmp_storage_root, session_provider, service) as client:
        yield client
