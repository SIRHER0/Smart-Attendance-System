"""إدارة سياقات التعرف على الوجوه أثناء جلسات الحضور."""

import secrets
import threading
import time

from contextlib import contextmanager


class ContextNotFoundError(Exception):
    """سياق التعرف غير موجود أو انتهت صلاحيته."""


class ContextAccessError(Exception):
    """محاولة الوصول إلى سياق لا يملكه المستخدم الحالي."""


class _ContextEntry:
    """يمثل سياق تعرف واحدًا محفوظًا على الخادم."""

    def __init__(self, context, doctor_id, session_id, created_at):
        self.context = context
        self.doctor_id = doctor_id
        self.session_id = session_id

        self.created_at = created_at
        self.last_accessed = created_at

        self.active_requests = 0
        self.closing = False

        # يمنع معالجة أكثر من إطار بالتوازي داخل السياق نفسه.
        self.processing_lock = threading.Lock()


class SessionContextManager:
    """إدارة سياقات التعرف باستخدام رموز عشوائية وتخزين مؤقت."""

    def __init__(self, ttl_seconds=300):
        if (
            isinstance(ttl_seconds, bool)
            or not isinstance(ttl_seconds, (int, float))
            or ttl_seconds <= 0
        ):
            raise ValueError("ttl_seconds must be a positive number.")

        self.ttl_seconds = float(ttl_seconds)

        self._contexts = {}

        # يحمي سجل السياقات والبيانات المشتركة بين الطلبات.
        self._lock = threading.Lock()

        # يسمح لعملية الإيقاف بانتظار انتهاء الطلبات النشطة.
        self._condition = threading.Condition(self._lock)

    def _remove_expired_locked(self):
        """يحذف السياقات منتهية الصلاحية.

        يجب استدعاء هذه الدالة أثناء امتلاك self._lock.
        """

        now = time.monotonic()
        expired_tokens = []

        for token, entry in self._contexts.items():
            if (
                entry.active_requests == 0
                and now - entry.last_accessed >= self.ttl_seconds
            ):
                expired_tokens.append(token)

        for token in expired_tokens:
            entry = self._contexts.pop(token)
            entry.closing = True

        return len(expired_tokens)

    def create_context(self, context, doctor_id, session_id):
        """يسجل سياق تعرف جديدًا ويرجع رمز الوصول إليه."""

        if not isinstance(context, dict):
            raise TypeError("context must be a dictionary.")

        if (
            isinstance(doctor_id, bool)
            or not isinstance(doctor_id, int)
            or doctor_id <= 0
        ):
            raise ValueError("doctor_id must be a positive integer.")

        if (
            isinstance(session_id, bool)
            or not isinstance(session_id, int)
            or session_id <= 0
        ):
            raise ValueError("session_id must be a positive integer.")

        with self._lock:
            self._remove_expired_locked()

            # إنشاء رمز عشوائي غير قابل للتخمين بسهولة.
            while True:
                token = secrets.token_urlsafe(32)

                if token not in self._contexts:
                    break

            now = time.monotonic()

            self._contexts[token] = _ContextEntry(
                context=context,
                doctor_id=doctor_id,
                session_id=session_id,
                created_at=now,
            )

            return token

    @contextmanager
    def use_context(self, token, doctor_id, session_id=None):
        """يتيح استخدام السياق مع منع تعارض طلبات الإطارات.

        يتم التحقق من ملكية السياق قبل إتاحته.
        """

        if not isinstance(token, str) or not token:
            raise ContextNotFoundError("Recognition context not found.")

        with self._lock:
            self._remove_expired_locked()

            entry = self._contexts.get(token)

            if entry is None or entry.closing:
                raise ContextNotFoundError(
                    "Recognition context not found or expired."
                )

            if entry.doctor_id != doctor_id:
                raise ContextAccessError(
                    "You do not have access to this recognition context."
                )

            if session_id is not None and entry.session_id != session_id:
                raise ContextAccessError(
                    "Recognition context does not belong to this session."
                )

            # تسجيل الطلب قبل تحرير القفل العام.
            entry.active_requests += 1
            entry.last_accessed = time.monotonic()

        try:
            # يمنع تشغيل process_frame بالتوازي لنفس السياق.
            with entry.processing_lock:
                if entry.closing:
                    raise ContextNotFoundError(
                        "Recognition context is closing."
                    )

                yield entry.context

        finally:
            with self._condition:
                entry.active_requests -= 1
                self._condition.notify_all()

    def stop_context(self, token, doctor_id):
        """يلغي سياق التعرف وينتظر انتهاء الطلبات النشطة."""

        if not isinstance(token, str) or not token:
            return False

        with self._condition:
            entry = self._contexts.get(token)

            if entry is None:
                return False

            if entry.doctor_id != doctor_id:
                raise ContextAccessError(
                    "You do not have access to this recognition context."
                )

            # منع أي طلب جديد من الحصول على السياق.
            del self._contexts[token]
            entry.closing = True

            # انتظار انتهاء أي معالجة جارية.
            while entry.active_requests > 0:
                self._condition.wait()

            return True

    def cleanup_expired(self):
        """يحذف جميع السياقات منتهية الصلاحية."""

        with self._lock:
            return self._remove_expired_locked()

    def get_active_context_count(self):
        """يرجع عدد السياقات المسجلة حاليًا."""

        with self._lock:
            self._remove_expired_locked()
            return len(self._contexts)


# نسخة مشتركة يستخدمها التطبيق.
session_context_manager = SessionContextManager()