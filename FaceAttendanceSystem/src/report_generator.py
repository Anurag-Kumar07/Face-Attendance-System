"""Monthly Excel attendance report generation."""

from __future__ import annotations

import calendar
from datetime import date
from pathlib import Path

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from config import REPORTS_DIR, ensure_directories
from database import DatabaseManager


class ReportGenerator:
    """Create Excel reports from attendance records."""

    def __init__(self, database: DatabaseManager | None = None) -> None:
        self.database = database or DatabaseManager()

    def generate_monthly_report(
        self,
        year: int | None = None,
        month: int | None = None,
    ) -> Path:
        """Generate and save a monthly attendance report."""
        today = date.today()
        year = year or today.year
        month = month or today.month
        total_days = calendar.monthrange(year, month)[1]

        rows = self.database.monthly_attendance_rows(year, month)
        report_rows: list[dict[str, object]] = []

        seen_students: set[str] = set()
        for row in rows:
            student_id = row["student_id"]
            seen_students.add(student_id)
            present_days = self.database.attendance_count_for_month(
                student_id, year, month
            )
            percentage = round((present_days / total_days) * 100, 2)
            report_rows.append(
                {
                    "Student ID": student_id,
                    "Student Name": row["name"],
                    "Date": row["date"] or f"{year:04d}-{month:02d}",
                    "Status": row["status"] or "Absent",
                    "Attendance Percentage": percentage,
                }
            )

        for student in self.database.get_all_students():
            if student.student_id not in seen_students:
                report_rows.append(
                    {
                        "Student ID": student.student_id,
                        "Student Name": student.name,
                        "Date": f"{year:04d}-{month:02d}",
                        "Status": "Absent",
                        "Attendance Percentage": 0.0,
                    }
                )

        ensure_directories()
        output_path = REPORTS_DIR / f"attendance_report_{year}_{month:02d}.xlsx"
        dataframe = pd.DataFrame(
            report_rows,
            columns=[
                "Student ID",
                "Student Name",
                "Date",
                "Status",
                "Attendance Percentage",
            ],
        )
        dataframe.to_excel(output_path, index=False, engine="openpyxl")
        self._format_workbook(output_path)
        return output_path

    def _format_workbook(self, output_path: Path) -> None:
        """Apply simple professional formatting to the Excel file."""
        from openpyxl import load_workbook

        workbook = load_workbook(output_path)
        sheet = workbook.active
        header_fill = PatternFill("solid", fgColor="1F4E78")
        header_font = Font(color="FFFFFF", bold=True)

        for cell in sheet[1]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center")

        for column_cells in sheet.columns:
            max_length = max(len(str(cell.value or "")) for cell in column_cells)
            column_letter = get_column_letter(column_cells[0].column)
            sheet.column_dimensions[column_letter].width = max(max_length + 2, 14)

        workbook.save(output_path)
