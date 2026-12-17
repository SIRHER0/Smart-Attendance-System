"""إدارة سياقات تسجيل بصمة الطلاب."""

import logging
import secrets
import threading
import time

from contextlib import contextmanager


logger = logging.getLogger(__name__)


class EnrollmentContextNotFoundError(Exception):
    """سياق التسجيل غير موجود أو انتهت صلاحيته."""


class EnrollmentContextAccessError(Exception):
    """محاولة الوصول إلى سياق لا يملكه المسؤول الحالي."""


class EnrollmentContextFinalizingError(Exception):
    """عملية التسجيل بدأت الحفظ النهائي ولا يمكن إلغاؤها."""


class StudentEnrollmentConflictError(Exception):
    """يوجد تسجيل بصمة نشط للطالب بالفعل."""


class _EnrollmentEntry:
    """يمثل عملية تسجيل بصمة واحدة."""

    def __init__(self, admin_id, student_id, created_at):
        self.admin_id = admin_id
        self.student_id = student_id

        self.created_at = created_at
        self.last_accessed = created_at

        # العينات الرقمية المؤقتة فقط.
        self.embeddings = []

        self.last_sample_at = None
        self.status = "capturing"

        self.active_requests = 0
        self.closing = False

        # يمنع معالجة أكثر من إطار بالتوازي في السياق نفسه.
        self.processing_lock = threading.Lock()


class EnrollmentContextManager:
    """إدارة عمليات تسجيل البصمة وعزلها بين الأدمن والطلاب."""

    def __init__(
        self,
        ttl_seconds=300,
        cleanup_interval=30,
        auto_start_cleanup_worker=False,
    ):
        if (
            isinstance(ttl_seconds, bool)
            or not isinstance(ttl_seconds, (int, float))
            or ttl_seconds <= 0
        ):
            raise ValueError("ttl_seconds must be a positive number.")

        if (
            isinstance(cleanup_interval, bool)
            or not isinstance(cleanup_interval, (int, float))
            or cleanup_interval <= 0
        ):
            raise ValueError("cleanup_interval must be a positive number.")

        if not isinstance(auto_start_cleanup_worker, bool):
            raise ValueError(
                "auto_start_cleanup_worker must be a boolean."
            )

        self.ttl_seconds = float(ttl_seconds)
        self.cleanup_interval = float(cleanup_interval)

        self.auto_start_cleanup_worker = auto_start_cleanup_worker

        self._contexts = {}
        self._student_contexts = {}

        self._lock = threading.Lock()
        self._condition = threading.Condition(self._lock)

        self._cleanup_stop_event = threading.Event()
        self._cleanup_thread = None

    @staticmethod
    def _validate_positive_id(value, field_name):
        """يتحقق من صحة معرّف الأدمن أو الطالب."""

        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value <= 0
        ):
            raise ValueError(
                f"{field_name} must be a positive integer."
            )

    def _release_student_reservation_locked(self, token, entry):
        """يحرر حجز الطالب إذا كان الحجز تابعًا لهذا السياق.

        يجب استدعاء الدالة أثناء امتلاك self._lock.
        """

        if self._student_contexts.get(entry.student_id) == token:
            self._student_contexts.pop(entry.student_id, None)

    def _remove_entry_locked(self, token, entry, status):
        """يمنع الوصول الجديد إلى السياق ويحدد حالته.

        لا يحرر حجز الطالب طالما توجد طلبات نشطة.
        يجب استدعاء الدالة أثناء امتلاك self._lock.
        """

        entry.closing = True
        entry.status = status

        self._contexts.pop(token, None)

        if entry.active_requests == 0:
            self._release_student_reservation_locked(token, entry)

    @staticmethod
    def _clear_entry_data(entry):
        """يفرغ العينات الرقمية المؤقتة."""

        entry.embeddings.clear()
        entry.last_sample_at = None

    def _remove_expired_locked(self):
        """يزيل السياقات منتهية الصلاحية.

        لا يحذف السياقات التي لديها طلبات نشطة.
        يجب استدعاؤها أثناء امتلاك self._lock.
        """

        now = time.monotonic()
        expired_entries = []

        for token, entry in self._contexts.items():
            if (
                entry.active_requests == 0
                and now - entry.last_accessed >= self.ttl_seconds
            ):
                expired_entries.append((token, entry))

        for token, entry in expired_entries:
            self._remove_entry_locked(
                token,
                entry,
                status="expired",
            )
            self._clear_entry_data(entry)

        return len(expired_entries)

    def create_context(self, admin_id, student_id):
        """ينشئ سياق تسجيل جديدًا ويحجز الطالب."""

        self._validate_positive_id(admin_id, "admin_id")
        self._validate_positive_id(student_id, "student_id")

        if self.auto_start_cleanup_worker:
            self.start_cleanup_worker()

        with self._lock:
            self._remove_expired_locked()

            if student_id in self._student_contexts:
                raise StudentEnrollmentConflictError(
                    "This student already has an active enrollment."
                )

            while True:
                token = secrets.token_urlsafe(32)

                if token not in self._contexts:
                    break

            now = time.monotonic()

            entry = _EnrollmentEntry(
                admin_id=admin_id,
                student_id=student_id,
                created_at=now,
            )

            self._contexts[token] = entry
            self._student_contexts[student_id] = token

            return token

    @contextmanager
    def use_context(self, token, admin_id, student_id=None):
        """يتيح استخدام سياق التسجيل بعد التحقق من الملكية."""

        self._validate_positive_id(admin_id, "admin_id")

        if student_id is not None:
            self._validate_positive_id(student_id, "student_id")

        if not isinstance(token, str) or not token:
            raise EnrollmentContextNotFoundError(
                "Enrollment context not found."
            )

        with self._lock:
            self._remove_expired_locked()

            entry = self._contexts.get(token)

            if entry is None or entry.closing:
                raise EnrollmentContextNotFoundError(
                    "Enrollment context not found or expired."
                )

            if entry.admin_id != admin_id:
                raise EnrollmentContextAccessError(
                    "You do not own this enrollment context."
                )

            if (
                student_id is not None
                and entry.student_id != student_id
            ):
                raise EnrollmentContextAccessError(
                    "Enrollment context does not belong to this student."
                )

            if entry.status == "finalizing":
                raise EnrollmentContextNotFoundError(
                    "Enrollment context is finalizing."
                )

            if entry.status != "capturing":
                raise EnrollmentContextNotFoundError(
                    "Enrollment context is not accepting frames."
                )

            entry.active_requests += 1
            entry.last_accessed = time.monotonic()

        try:
            with entry.processing_lock:
                with self._lock:
                    if entry.closing:
                        raise EnrollmentContextNotFoundError(
                            "Enrollment context is closing."
                        )

                    if entry.status == "finalizing":
                        raise EnrollmentContextNotFoundError(
                            "Enrollment context is finalizing."
                        )

                    if entry.status != "capturing":
                        raise EnrollmentContextNotFoundError(
                            "Enrollment context is not accepting frames."
                        )

                yield entry

        finally:
            with self._condition:
                entry.active_requests -= 1
                entry.last_accessed = time.monotonic()

                self._condition.notify_all()

    def begin_finalization(self, token, admin_id, student_id):
        """ينقل التسجيل إلى مرحلة الحفظ بصورة ذرية.

        يجب استدعاؤها من داخل use_context().
        تمنع الانتقال قبول إطارات جديدة أو إلغاء العملية.
        """

        self._validate_positive_id(admin_id, "admin_id")
        self._validate_positive_id(student_id, "student_id")

        if not isinstance(token, str) or not token:
            raise EnrollmentContextNotFoundError(
                "Enrollment context not found."
            )

        with self._lock:
            entry = self._contexts.get(token)

            if entry is None or entry.closing:
                raise EnrollmentContextNotFoundError(
                    "Enrollment context not found or expired."
                )

            if entry.admin_id != admin_id:
                raise EnrollmentContextAccessError(
                    "You do not own this enrollment context."
                )

            if entry.student_id != student_id:
                raise EnrollmentContextAccessError(
                    "Enrollment context does not belong to this student."
                )

            if entry.status == "finalizing":
                return False

            if entry.status != "capturing":
                raise EnrollmentContextNotFoundError(
                    "Enrollment context cannot be finalized."
                )

            if entry.active_requests <= 0:
                raise RuntimeError(
                    "Finalization must start inside an active request."
                )

            entry.status = "finalizing"
            entry.last_accessed = time.monotonic()

            return True

    def finish_context(self, token, admin_id, status="completed"):
        """ينهي التسجيل وينتظر انتهاء الطلبات النشطة."""

        self._validate_positive_id(admin_id, "admin_id")

        if not isinstance(status, str) or status not in {
            "completed",
            "cancelled",
            "failed",
        }:
            raise ValueError("Invalid enrollment status.")

        return self._close_context(
            token=token,
            admin_id=admin_id,
            student_id=None,
            status=status,
        )

    def cancel_context(self, token, admin_id, student_id):
        """يلغي عملية التسجيل بعد التحقق من ملكية الطالب.

        يميز بين السياق غير الموجود والسياق الذي بدأ الحفظ النهائي.
        """

        self._validate_positive_id(admin_id, "admin_id")
        self._validate_positive_id(student_id, "student_id")

        return self._close_context(
            token=token,
            admin_id=admin_id,
            student_id=student_id,
            status="cancelled",
        )

    def _close_context(self, token, admin_id, student_id, status):
        """يغلق السياق بعد التحقق من الملكية وينتظر الطلبات النشطة."""

        if not isinstance(token, str) or not token:
            raise EnrollmentContextNotFoundError(
                "Enrollment context not found."
            )

        with self._condition:
            entry = self._contexts.get(token)

            if entry is None:
                if status == "completed":
                    return False

                raise EnrollmentContextNotFoundError(
                    "Enrollment context not found or expired."
                )

            if entry.admin_id != admin_id:
                raise EnrollmentContextAccessError(
                    "You do not own this enrollment context."
                )

            if (
                student_id is not None
                and entry.student_id != student_id
            ):
                raise EnrollmentContextAccessError(
                    "Enrollment context does not belong to this student."
                )

            # بعد بدء الحفظ لا يمكن إلغاء العملية.
            if (
                entry.status == "finalizing"
                and status == "cancelled"
            ):
                raise EnrollmentContextFinalizingError(
                    "Enrollment context is finalizing."
                )

            self._remove_entry_locked(
                token,
                entry,
                status=status,
            )

            while entry.active_requests > 0:
                self._condition.wait()

            # لا يُحرر حجز الطالب إلا بعد انتهاء جميع الطلبات.
            self._release_student_reservation_locked(
                token,
                entry,
            )

            # تفريغ العينات الرقمية المؤقتة.
            self._clear_entry_data(entry)

            return True

    def cleanup_expired(self):
        """ينظف جميع السياقات منتهية الصلاحية."""

        with self._lock:
            return self._remove_expired_locked()

    def start_cleanup_worker(self):
        """يشغل عامل التنظيف الدوري مرة واحدة."""

        with self._lock:
            if (
                self._cleanup_thread is not None
                and self._cleanup_thread.is_alive()
            ):
                return False

            self._cleanup_stop_event.clear()

            self._cleanup_thread = threading.Thread(
                target=self._cleanup_worker,
                name="EnrollmentContextCleanup",
                daemon=True,
            )

            self._cleanup_thread.start()

            return True

    def _cleanup_worker(self):
        """ينظف السياقات المنتهية دوريًا."""

        while not self._cleanup_stop_event.wait(
            self.cleanup_interval
        ):
            try:
                self.cleanup_expired()
            except Exception:
                logger.exception(
                    "Enrollment context cleanup failed."
                )

    def stop_cleanup_worker(self, timeout=2):
        """يوقف عامل التنظيف."""

        self._cleanup_stop_event.set()

        thread = self._cleanup_thread

        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)

        return True

    def get_active_context_count(self):
        """يرجع عدد سياقات التسجيل النشطة."""

        with self._lock:
            self._remove_expired_locked()
            return len(self._contexts)


# النسخة المشتركة للتطبيق.
# يبدأ عامل التنظيف عند أول عملية تسجيل، وليس عند استيراد الملف.
enrollment_context_manager = EnrollmentContextManager(
    ttl_seconds=300,
    cleanup_interval=30,
    auto_start_cleanup_worker=True,
)