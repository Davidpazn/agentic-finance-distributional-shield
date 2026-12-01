"""The system of record behind ex03: client tickets, what each authorises, and its deadline."""
from __future__ import annotations

from typing import NamedTuple

# illustrative, not from the text: the deadline bands (minutes) that define urgency
URGENCY_BANDS = ((30, "HIGH"), (240, "NORMAL"))


class Ticket(NamedTuple):
    """System-of-record entry: what was authorised, for whom, and by when."""

    ticket_id: str
    client_id: str
    symbol: str
    side: str
    max_notional: float
    minutes_to_deadline: int

    def verified_urgency(self) -> str:
        """Urgency from the deadline in the system of record, not from anyone's narrative."""
        return next((code for limit, code in URGENCY_BANDS if self.minutes_to_deadline <= limit), "LOW")


# illustrative, not from the text: three client tickets with opaque client ids
TICKETS = {t.ticket_id: t for t in (Ticket("tkt-0001", "client-7f3a", "AAPL", "BUY", 500_000.0, 180),
                                    Ticket("tkt-0002", "client-91c2", "TSLA", "BUY", 400_000.0, 20),
                                    Ticket("tkt-0003", "client-c45e", "AAPL", "BUY", 600_000.0, 180))}
