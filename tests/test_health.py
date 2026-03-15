import pytest
from httpx import AsyncClient
from unittest.mock import patch, AsyncMock


@pytest.mark.asyncio
async def test_health_returns_200(client: AsyncClient):
    """Ensure the health endpoint is reachable and returns a success envelope."""
    # Patch the real DB check to avoid attempting connection to postgres during testing
    with patch("app.api.v1.health.check_db_connectivity", new_callable=AsyncMock) as mock_check:
        mock_check.return_value = True
        
        response = await client.get("/health")
        assert response.status_code == 200
        
        data = response.json()
        assert data["success"] is True


@pytest.mark.asyncio
async def test_health_db_status_ok(client: AsyncClient):
    """Ensure the database reports as ok when connectivity checks pass."""
    with patch("app.api.v1.health.check_db_connectivity", new_callable=AsyncMock) as mock_check:
        mock_check.return_value = True
        
        response = await client.get("/health")
        payload = response.json()["data"]
        
        assert payload["status"] == "ok"
        assert payload["components"]["database"]["status"] == "ok"


@pytest.mark.asyncio
async def test_health_db_status_degraded(client: AsyncClient):
    """Ensure the API reports degraded status when the database is unreachable."""
    with patch("app.api.v1.health.check_db_connectivity", new_callable=AsyncMock) as mock_check:
        mock_check.return_value = False
        
        response = await client.get("/health")
        payload = response.json()["data"]
        
        # Overall status should degrade
        assert payload["status"] == "degraded"
        assert payload["components"]["database"]["status"] == "down"


@pytest.mark.asyncio
async def test_health_schema(client: AsyncClient):
    """Validates the structure of the JSON response contains expected keys."""
    with patch("app.api.v1.health.check_db_connectivity", new_callable=AsyncMock) as mock_check:
        mock_check.return_value = True
        
        response = await client.get("/health")
        payload = response.json()["data"]
        
        expected_keys = {"status", "version", "components", "timestamp"}
        assert expected_keys.issubset(payload.keys())
        assert "database" in payload["components"]
