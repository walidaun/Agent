import asyncio
from datetime import datetime, timezone
from sqlalchemy import select
from passlib.context import CryptContext

from app.db.session import SessionLocal
from app.models import User


pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

def fake_hash_password(pw: str) -> str:
    return pwd_context.hash(pw)


async def seed_fake_data():
    async with SessionLocal() as session:
        res = await session.execute(select(User))
        if res.scalar():
            print("Users already exist, skip seeding.")
            return

        user = User(
            email="123@123.com",
            hashed_password=fake_hash_password("123"),
            full_name="User 123 Backend",
            created_at=datetime.now(timezone.utc),
        )
        session.add(user)
        await session.commit()
        await session.refresh(user)
        print("Fake user seeded. No demo conversations.")

if __name__ == "__main__":
    asyncio.run(seed_fake_data())
