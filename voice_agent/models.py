from enum import Enum, auto
from dataclasses import dataclass
from typing import Optional, Dict

class CallStep(Enum):
    GREETING_AND_NAME = auto()
    GREETING_AND_RECOGNITION = auto()   # Handles Memory Across Calls
    ASK_INTEREST = auto()               # Identifies interest & intent
    PITCH_AND_PROPERTY_MATCH = auto()   # AI Property Matching & RAG
    FLEXIBLE_SITE_VISIT = auto()        # Flexible Date/Time Parsing
    FINAL_RECONFIRMATION = auto()       # Pre-booking Verification
    OFFER_ACCOUNT_CREATION = auto()     # Account Creation Consent
    QUALIFIED_CLOSE = auto()            # Booking & Dispatch
    RESCHEDULE_OR_CANCEL = auto()       # Managing Existing Bookings
    HANDOFF_TO_HUMAN = auto()           # Escalation Engine
    NOT_INTERESTED = auto()             # Polite Exit

@dataclass
class CustomerBuyerProfile:
    phone_number: str
    user_id: Optional[str] = None
    user_name: Optional[str] = None
    is_returning_customer: bool = False
    
    # Requirement Memory
    bhk_preference: Optional[str] = None
    budget_range: Optional[str] = None
    preferred_location: str = "Gachibowli"
    matched_property_id: Optional[str] = None
    matched_property_name: Optional[str] = None
    location_rejected: bool = False
    
    # Booking State
    has_existing_booking: bool = False
    visit_day: Optional[str] = None
    visit_time: Optional[str] = None
    
    # Account Consent & Link
    account_consent_given: bool = False
    account_created: bool = False
    
    # Lead Scoring & Intelligence
    lead_score: int = 0
    buying_timeline: str = "1-3 months"
    priority: str = "WARM"              # COLD, WARM, HOT
    sentiment: str = "Neutral"
    human_escalation_reason: Optional[str] = None

GLOBAL_SESSION_STATE: Dict[str, CustomerBuyerProfile] = {}
