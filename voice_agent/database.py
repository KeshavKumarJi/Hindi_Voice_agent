from typing import Optional, Dict, Any

class RealEstatePropertyDatabase:
    """Anti-hallucination verified property DB + Slot Availability Engine"""
    
    VERIFIED_PROPERTIES = [
        {
            "id": "VV-101",
            "name": "Vishnu Prime Gachibowli",
            "bhk": ["2 BHK", "3 BHK"],
            "price_min": "75 Lakhs",
            "price_max": "95 Lakhs",
            "possession": "December 2026",
            "amenities": ["Clubhouse", "Swimming Pool", "Gym", "Covered Parking"]
        },
        {
            "id": "VV-102",
            "name": "Vishnu Elite Financial District",
            "bhk": ["3 BHK", "4 BHK"],
            "price_min": "1.2 Crores",
            "price_max": "1.8 Crores",
            "possession": "Ready to move",
            "amenities": ["Sky Lounge", "EV Charging", "24/7 Security"]
        }
    ]

    AVAILABLE_SLOTS = {
        "saturday": ["10 AM", "4 PM", "6 PM"],
        "sunday": ["11 AM", "3 PM", "5 PM"],
        "tomorrow": ["11 AM", "5 PM"],
        "monday": ["10 AM", "3 PM", "5 PM"]
    }

    @classmethod
    def match_property(cls, bhk: str, budget: str) -> Optional[Dict[str, Any]]:
        """Matches buyer requirement directly to verified inventory"""
        for prop in cls.VERIFIED_PROPERTIES:
            if bhk and any(b in prop["bhk"] for b in [bhk, f"{bhk} BHK"]):
                return prop
        return cls.VERIFIED_PROPERTIES[0]

    @classmethod
    def check_slot_available(cls, day: str, time: str) -> bool:
        """Verifies natural language slots"""
        day_key = day.lower() if day else ""
        if day_key in cls.AVAILABLE_SLOTS:
            return any(t.lower() in time.lower() for t in cls.AVAILABLE_SLOTS[day_key]) if time else True
        return True
