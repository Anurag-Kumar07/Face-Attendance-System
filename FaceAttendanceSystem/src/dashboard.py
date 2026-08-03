"""Tkinter dashboard and GUI screens."""

from __future__ import annotations

import calendar
import threading
import tkinter as tk
from datetime import date
from tkinter import messagebox, ttk

from attendance import AttendanceService
from camera import CameraError
from database import DatabaseManager
from registration import RegistrationService
from report_generator import ReportGenerator


class DashboardApp(tk.Tk):
    """Main desktop application window."""

    def __init__(self) -> None:
        super().__init__()
        self.title("AI Face Recognition Attendance Management System")
        self.geometry("980x640")
        self.minsize(900, 580)
        self.configure(bg="#f4f7fb")

        self.database = DatabaseManager()
        self.registration_service = RegistrationService(self.database)
        self.report_generator = ReportGenerator(self.database)

        self._configure_style()
        self._build_layout()
        self.refresh_stats()

    def _configure_style(self) -> None:
        """Configure ttk styles for a modern interface."""
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("Title.TLabel", font=("Segoe UI", 22, "bold"), background="#f4f7fb")
        style.configure("Card.TFrame", background="#ffffff", relief="flat")
        style.configure("CardTitle.TLabel", font=("Segoe UI", 11), background="#ffffff")
        style.configure("CardValue.TLabel", font=("Segoe UI", 24, "bold"), background="#ffffff")
        style.configure("Action.TButton", font=("Segoe UI", 13, "bold"), padding=14)
        style.configure("Treeview", rowheight=28, font=("Segoe UI", 10))
        style.configure("Treeview.Heading", font=("Segoe UI", 10, "bold"))

    def _build_layout(self) -> None:
        """Build dashboard widgets."""
        header = ttk.Label(
            self,
            text="AI Face Recognition Attendance Management System",
            style="Title.TLabel",
        )
        header.pack(pady=(24, 12))

        stats_frame = ttk.Frame(self, style="Card.TFrame")
        stats_frame.pack(fill="x", padx=28, pady=12)

        self.stat_labels: dict[str, ttk.Label] = {}
        labels = [
            ("total_students", "Total Students"),
            ("today_attendance", "Today's Attendance"),
            ("present", "Present"),
            ("absent", "Absent"),
            ("attendance_percentage", "Attendance %"),
        ]
        for index, (key, title) in enumerate(labels):
            card = ttk.Frame(stats_frame, style="Card.TFrame", padding=16)
            card.grid(row=0, column=index, sticky="nsew", padx=6, pady=6)
            stats_frame.columnconfigure(index, weight=1)
            ttk.Label(card, text=title, style="CardTitle.TLabel").pack(anchor="w")
            value = ttk.Label(card, text="0", style="CardValue.TLabel")
            value.pack(anchor="w", pady=(8, 0))
            self.stat_labels[key] = value

        button_frame = ttk.Frame(self, style="Card.TFrame", padding=20)
        button_frame.pack(fill="x", padx=28, pady=14)

        actions = [
            ("Register Student", self.open_registration_window),
            ("Mark Attendance", self.start_attendance_thread),
            ("View Students", self.open_students_window),
            ("Generate Report", self.generate_report),
            ("Exit", self.destroy),
        ]
        for index, (text, command) in enumerate(actions):
            button = ttk.Button(
                button_frame,
                text=text,
                command=command,
                style="Action.TButton",
            )
            button.grid(row=0, column=index, sticky="ew", padx=6)
            button_frame.columnconfigure(index, weight=1)

        hint = ttk.Label(
            self,
            text="Camera windows: press Q to close when finished.",
            background="#f4f7fb",
            foreground="#596579",
            font=("Segoe UI", 10),
        )
        hint.pack(pady=8)

    def refresh_stats(self) -> None:
        """Refresh dashboard stat cards."""
        stats = self.database.dashboard_stats()
        for key, label in self.stat_labels.items():
            value = stats[key]
            label.configure(text=f"{value}%" if key == "attendance_percentage" else str(value))
        self.after(5000, self.refresh_stats)

    def open_registration_window(self) -> None:
        """Open student registration form."""
        window = tk.Toplevel(self)
        window.title("Register Student")
        window.geometry("460x430")
        window.configure(bg="#f4f7fb")
        window.resizable(False, False)

        form = ttk.Frame(window, padding=24)
        form.pack(fill="both", expand=True, padx=24, pady=24)

        entries: dict[str, ttk.Entry] = {}
        fields = [("student_id", "Student ID"), ("name", "Name"), ("age", "Age"), ("course", "Course")]
        for row, (key, label_text) in enumerate(fields):
            ttk.Label(form, text=label_text, font=("Segoe UI", 11)).grid(
                row=row, column=0, sticky="w", pady=8
            )
            entry = ttk.Entry(form, font=("Segoe UI", 11), width=30)
            entry.grid(row=row, column=1, sticky="ew", pady=8)
            entries[key] = entry

        def submit() -> None:
            button.configure(state="disabled")

            def worker() -> None:
                try:
                    message = self.registration_service.register_student(
                        entries["student_id"].get(),
                        entries["name"].get(),
                        entries["age"].get(),
                        entries["course"].get(),
                    )
                    self.after(0, lambda: messagebox.showinfo("Success", message))
                    self.after(0, window.destroy)
                except CameraError as exc:
                    self.after(0, lambda: messagebox.showerror("Camera Error", str(exc)))
                except Exception as exc:
                    self.after(0, lambda: messagebox.showerror("Registration Error", str(exc)))
                finally:
                    self.after(0, lambda: button.configure(state="normal"))

            threading.Thread(target=worker, daemon=True).start()

        button = ttk.Button(
            form,
            text="Register Student",
            command=submit,
            style="Action.TButton",
        )
        button.grid(row=len(fields), column=0, columnspan=2, sticky="ew", pady=24)
        form.columnconfigure(1, weight=1)

    def start_attendance_thread(self) -> None:
        """Start attendance recognition without freezing the dashboard."""
        def worker() -> None:
            try:
                AttendanceService(self.database).mark_attendance_from_camera()
            except CameraError as exc:
                self.after(0, lambda: messagebox.showerror("Camera Error", str(exc)))
            except Exception as exc:
                self.after(0, lambda: messagebox.showerror("Attendance Error", str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def open_students_window(self) -> None:
        """Display all registered students."""
        window = tk.Toplevel(self)
        window.title("Registered Students")
        window.geometry("700x420")

        tree = ttk.Treeview(
            window,
            columns=("student_id", "name", "age", "course"),
            show="headings",
        )
        for key, heading in (
            ("student_id", "Student ID"),
            ("name", "Name"),
            ("age", "Age"),
            ("course", "Course"),
        ):
            tree.heading(key, text=heading)
            tree.column(key, width=150, anchor="center")
        tree.pack(fill="both", expand=True, padx=18, pady=18)

        for student in self.database.get_all_students():
            tree.insert(
                "",
                "end",
                values=(student.student_id, student.name, student.age, student.course),
            )

    def generate_report(self) -> None:
        """Generate the current month's attendance report."""
        today = date.today()
        try:
            output_path = self.report_generator.generate_monthly_report(today.year, today.month)
        except Exception as exc:
            messagebox.showerror("Report Error", str(exc))
            return

        month_name = calendar.month_name[today.month]
        messagebox.showinfo(
            "Report Generated",
            f"{month_name} {today.year} report saved:\n{output_path}",
        )
