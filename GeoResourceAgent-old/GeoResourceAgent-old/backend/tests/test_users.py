import pytest


@pytest.mark.asyncio
async def test_register(client):
    res = await client.post("/api/v1/users/register", json={"email": "a@test.com", "password": "pass123"})
    assert res.status_code == 200
    assert res.json()["email"] == "a@test.com"


@pytest.mark.asyncio
async def test_register_duplicate_email(client):
    await client.post("/api/v1/users/register", json={"email": "a@test.com", "password": "pass123"})
    res = await client.post("/api/v1/users/register", json={"email": "a@test.com", "password": "pass123"})
    assert res.status_code != 200


@pytest.mark.asyncio
async def test_login(client):
    await client.post("/api/v1/users/register", json={"email": "a@test.com", "password": "pass123"})
    res = await client.post("/api/v1/users/login", json={"email": "a@test.com", "password": "pass123"})
    assert res.status_code == 200
    assert "access_token" in res.json()


@pytest.mark.asyncio
async def test_login_wrong_password(client):
    await client.post("/api/v1/users/register", json={"email": "a@test.com", "password": "pass123"})
    res = await client.post("/api/v1/users/login", json={"email": "a@test.com", "password": "wrong"})
    assert res.status_code == 401


@pytest.mark.asyncio
async def test_me(auth_client):
    res = await auth_client.get("/api/v1/users/me")
    assert res.status_code == 200
    assert res.json()["email"] == "test@test.com"
