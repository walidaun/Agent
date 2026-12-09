import glob
import json
import os
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, UploadFile, File
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import PLOTS_DIR, UPLOADS_DIR
from app.core.security import get_current_user, verify_access_token
from app.db.session import get_db
from app.models import User
from app.models.uploaded_file import UploadedFile
from app.models.generated_plot import GeneratedPlot

router = APIRouter(
    prefix="/api/v1/files",
    tags=["files"]
)


@router.post("/upload")
async def upload_file(
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Upload a file and return its generated ID and absolute path."""
    file_id = str(uuid.uuid4())
    ext = os.path.splitext(file.filename or "")[1].lower() or ""
    safe_ext = ext if ext in (".csv", ".las", ".txt", ".tsv", ".dat", ".xlsx", ".xls") else ""
    file_path = os.path.join(UPLOADS_DIR, f"{file_id}{safe_ext}")
    absolute_path = os.path.abspath(file_path)

    with open(file_path, "wb") as f:
        content = await file.read()
        f.write(content)

    record = UploadedFile(
        file_id=file_id,
        user_id=current_user.user_id if current_user else None,
        original_filename=file.filename,
        path=absolute_path,
        created_at=datetime.now(timezone.utc),
    )
    db.add(record)
    await db.commit()

    return {
        "file_id": file_id,
        "filename": file.filename,
        "path": absolute_path,
    }


@router.get("/download/{file_id}")
async def download_file(
    file_id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Download a previously uploaded file by its ID."""
    stmt = select(UploadedFile).where(UploadedFile.file_id == file_id)
    result = await db.execute(stmt)
    record = result.scalar_one_or_none()

    if not record:
        raise HTTPException(status_code=404, detail="File not found")
    if current_user and record.user_id and record.user_id != current_user.user_id:
        raise HTTPException(status_code=403, detail="Access denied")

    if not os.path.exists(record.path):
        # Fallback: glob by file_id in case record path drifted
        matches = glob.glob(os.path.join(UPLOADS_DIR, f"{file_id}.*"))
        if not matches:
            raise HTTPException(status_code=404, detail="File not found on disk")
        file_path = matches[0]
    else:
        file_path = record.path

    ext = os.path.splitext(file_path)[1]
    return FileResponse(
        path=file_path,
        filename=f"{file_id}{ext}",
        media_type="application/octet-stream",
    )


@router.get("/comparison-table/{table_id}")
def get_comparison_table(table_id: str, _: None = Depends(verify_access_token)):
    """Serve a generated multi-well comparison CSV by its table_id."""
    if not table_id.replace("-", "").isalnum() or ".." in table_id:
        raise HTTPException(status_code=400, detail="Invalid table_id")
    file_path = os.path.join(PLOTS_DIR, f"comparison_{table_id}.csv")
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="Comparison table not found")
    return FileResponse(
        path=file_path,
        media_type="text/csv",
        filename=f"comparison_{table_id}.csv",
        headers={"Content-Disposition": f"attachment; filename=comparison_{table_id}.csv"},
    )


def _validate_plot_id(plot_id: str) -> None:
    if not plot_id.replace("-", "").isalnum() or ".." in plot_id:
        raise HTTPException(status_code=400, detail="Invalid plot_id")


async def _check_plot_ownership(plot_id: str, current_user: User, db: AsyncSession) -> str:
    """Return the plot file path after verifying ownership. Raises 403/404 as needed."""
    _validate_plot_id(plot_id)
    stmt = select(GeneratedPlot).where(GeneratedPlot.plot_id == plot_id)
    result = await db.execute(stmt)
    record = result.scalar_one_or_none()

    if record and current_user and record.user_id and record.user_id != current_user.user_id:
        raise HTTPException(status_code=403, detail="Access denied")

    file_path = os.path.join(PLOTS_DIR, f"{plot_id}.png")
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="Plot not found")
    return file_path


@router.get("/plot/{plot_id}")
async def get_plot(
    plot_id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Serve a generated plot image."""
    file_path = await _check_plot_ownership(plot_id, current_user, db)
    return FileResponse(path=file_path, media_type="image/png")


@router.get("/plot/{plot_id}/download")
async def download_plot(
    plot_id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Download the plot as PNG (Content-Disposition: attachment)."""
    file_path = await _check_plot_ownership(plot_id, current_user, db)
    return FileResponse(
        path=file_path,
        media_type="image/png",
        filename=f"facies_plot_{plot_id}.png",
        headers={"Content-Disposition": f"attachment; filename=facies_plot_{plot_id}.png"},
    )


@router.get("/plot/{plot_id}/data")
async def get_plot_data(
    plot_id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Return JSON data for interactive hover (depth, curves, formation per point)."""
    _validate_plot_id(plot_id)
    stmt = select(GeneratedPlot).where(GeneratedPlot.plot_id == plot_id)
    result = await db.execute(stmt)
    record = result.scalar_one_or_none()

    if record and current_user and record.user_id and record.user_id != current_user.user_id:
        raise HTTPException(status_code=403, detail="Access denied")

    data_path = os.path.join(PLOTS_DIR, f"{plot_id}.json")
    if not os.path.exists(data_path):
        raise HTTPException(status_code=404, detail="Plot data not found")
    with open(data_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data
