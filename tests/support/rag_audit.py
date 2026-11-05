"""Stand ins for the audit writer in the tests of the rag service."""

from services.rag.audit import AuditRecord


class RecordingAudit:
    """Keeps every record it is given, in order."""

    def __init__(self) -> None:
        self.records: list[AuditRecord] = []

    def submit(self, record: AuditRecord) -> None:
        self.records.append(record)


class RaisingAudit:
    """A writer that breaks its promise and raises: the answer must still finish."""

    def submit(self, record: AuditRecord) -> None:
        raise RuntimeError("the writer broke its promise")
