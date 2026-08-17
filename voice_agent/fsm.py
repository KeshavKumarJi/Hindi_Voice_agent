import asyncio
import re
from typing import Optional, Dict, Any
from voice_agent.config import logger
from voice_agent.models import CallStep, CustomerBuyerProfile
from voice_agent.database import RealEstatePropertyDatabase

def normalize_phonetics(text: str) -> str:
    if not text:
        return text
    # Map Gachibowli phonetic variations
    cleaned = re.sub(r"\b(gachi\s+bowli|gachi|gachy)\b", "gachibowli", text, flags=re.IGNORECASE)
    cleaned = cleaned.replace("कच्ची बोली", "गचीबोवली")
    cleaned = cleaned.replace("कच्ची वॉल्यूम", "गचीबोवली")
    cleaned = cleaned.replace("गची बॉवली", "गचीबोवली")
    cleaned = cleaned.replace("गची बोली", "गचीबोवली")
    
    # Map BHK phonetic variations
    cleaned = re.sub(r"\b(bhp|bhke)\b", "bhk", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.replace("बी एच पी", "BHK")
    cleaned = cleaned.replace("बीएचपी", "BHK")
    cleaned = cleaned.replace("बी एच के", "BHK")
    cleaned = cleaned.replace("बीएचके", "BHK")
    return cleaned

class VoiceAgentFSM:
    def __init__(self, phone_number: str = "+919999999999", existing_profile: Optional[CustomerBuyerProfile] = None):
        self.db = RealEstatePropertyDatabase()
        
        # Memory Across Calls initialization
        if existing_profile:
            self.data = existing_profile
            self.data.is_returning_customer = True
            self.step = CallStep.GREETING_AND_RECOGNITION
        else:
            self.data = CustomerBuyerProfile(phone_number=phone_number)
            self.step = CallStep.GREETING_AND_NAME

    # -------------------------------------------------------------------------
    # DETERMINISTIC FAST-PATHS FOR ULTRA-LOW LATENCY
    # -------------------------------------------------------------------------
    def get_fast_path_response(self, text: str, step: CallStep) -> Optional[tuple[str, CallStep]]:
        text_clean = text.strip().lower()
        
        # Global deflections: Selling Inquiries & Out-of-Scope
        sell_keywords = ["sell", "bechna", "bech", "बेचना", "बेच", "plot bech", "flat bech"]
        if any(sk in text_clean for sk in sell_keywords):
            self.data.human_escalation_reason = "Selling Inquiry: wants to sell property"
            return ("समझ गया! प्रॉपर्टी सेल (sell) करने के लिए हमारी डेडिकेटेड स्पेशलिस्ट टीम आपको डायरेक्टली कॉल करके गाइड करेगी। क्या मैं आपका प्रिफर्ड टाइम या लोकेशन नोट कर सकती हूँ?", CallStep.HANDOFF_TO_HUMAN)

        off_topic_keywords = ["loan", "legal", "dispute", "interest rate", "emi", "calculator", "विवाद", "लोन", "ब्याज"]
        if any(ot in text_clean for ot in off_topic_keywords):
            self.data.human_escalation_reason = f"Out-of-Scope question: '{text}'"
            return ("इस बारे में हमारी एक्सपर्ट टीम आपको कॉल पे डिटेल में बता देगी। क्या आप चाहेंगे कि हमारा एजेंट आपसे कॉन्टैक्ट करे?", CallStep.HANDOFF_TO_HUMAN)

        # Simple greetings
        greetings = ["hello", "hi", "hey", "नमस्ते", "नमस्कार", "हेलो", "hallo"]
        if any(g in text_clean for g in greetings) and step == CallStep.GREETING_AND_NAME:
            return ("नमस्ते, मैं अनन्या, विष्णु वेंचर्स से कॉल कर रही हूँ। आपका नाम क्या है?", CallStep.GREETING_AND_NAME)
            
        # Simple Yes/No matching lists
        yes_words = ["हाँ", "yes", "ok", "sure", "हाँ जी", "कर दीजिये", "ठीक है", "बिल्कुल", "correct", "yep", "haan", "haji"]
        no_words = ["नहीं", "no", "not interested", "नहीं चाहिए", "na", "nahi", "nah", "cancel"]

        if step == CallStep.ASK_INTEREST:
            if any(y in text_clean for y in yes_words):
                return ("हमारे पास गचीबोवली में बहुत ही शानदार 2 BHK और 3 BHK फ्लैट्स उपलब्ध हैं। आपका क्या बजट और BHK प्रेफरेंस है?", CallStep.PITCH_AND_PROPERTY_MATCH)
            elif any(n in text_clean for n in no_words):
                return ("परेशान करने के लिए माफी चाहती हूँ। आपका दिन शुभ हो!", CallStep.NOT_INTERESTED)

        elif step == CallStep.OFFER_ACCOUNT_CREATION:
            if any(y in text_clean for y in yes_words):
                self.data.account_consent_given = True
                self.data.account_created = True
                self._trigger_post_call_automations_async_scheduled()
                return ("धन्यवाद! आपका साइट विजिट स्लॉट बुक हो गया है। व्हाट्सएप पर मैंने डिटेल्स भेज दी हैं।", CallStep.QUALIFIED_CLOSE)
            elif any(n in text_clean for n in no_words):
                self._trigger_post_call_automations_async_scheduled()
                return ("कोई बात नहीं! आपका साइट विजिट स्लॉट बुक हो गया है। व्हाट्सएप पर डिटेल्स भेज दी हैं।", CallStep.QUALIFIED_CLOSE)
                
        elif step == CallStep.GREETING_AND_RECOGNITION:
            if self.data.has_existing_booking:
                if any(y in text_clean for y in yes_words):
                    return ("बहुत बढ़िया, आपकी साइट विजिट कन्फर्म हो गई है। हम व्हाट्सएप पर लोकेशन शेयर कर रहे हैं।", CallStep.QUALIFIED_CLOSE)
                elif any(n in text_clean for n in no_words):
                    return ("ठीक है, साइट विजिट रीशेड्यूल करने के लिए आप कौन सा दिन और समय प्रेफर करेंगे?", CallStep.RESCHEDULE_OR_CANCEL)
                    
        return None

    # -------------------------------------------------------------------------
    # DYNAMIC MICRO-PROMPT GENERATOR (~40 Tokens per turn for ultra-low latency)
    # -------------------------------------------------------------------------
    def get_active_micro_prompt(self) -> str:
        base_rules = (
            "अनन्या (Vishnu Ventures, हैदराबाद) बनें।\n"
            "नियम:\n"
            "1. देवनागरी में English शब्द (फ्लैट्स, बजट, साइट विजिट, कन्फर्म) के साथ बोली जाने वाली हिंदी।\n"
            "2. Max 10-12 शब्द। कम लेटेंसी के लिए छोटे वाक्य।\n"
            "3. अज्ञात/कीमत पूछने पर कहें: 'यह जानकारी मैं अभी कन्फर्म नहीं कर सकती। हमारी टीम आपको बता देगी।'\n"
            "4. कोई स्टेट लेबल (जैसे STATE 0) न लिखें। केवल साफ़ संवाद।\n"
            "5. बेचने (selling property) की पूछताछ पर कहें कि समर्पित स्पेशलिस्ट टीम संपर्क करेगी।\n"
            "6. आउट-ऑफ-स्कोप/अनावश्यक सवालों (लोन कैलकुलेशन, कानूनी मुद्दे) पर कहें कि एक्सपर्ट टीम संपर्क करेगी, खुद न बनाएं।"
        )

        if self.step == CallStep.GREETING_AND_NAME:
            return f"{base_rules}\nकार्य: परिचय दें, नाम पूछें।"

        elif self.step == CallStep.GREETING_AND_RECOGNITION:
            if self.data.is_returning_customer and self.data.user_name:
                if self.data.has_existing_booking:
                    return (
                        f"{base_rules}\n"
                        f"कार्य: {self.data.user_name} जी का स्वागत करें। {self.data.visit_day} {self.data.visit_time} की साइट विजिट बताएं। पुष्टि/रीशेड्यूल पूछें।"
                    )
                return (
                    f"{base_rules}\n"
                    f"कार्य: {self.data.user_name} जी का स्वागत करें। पिछली बार {self.data.bhk_preference or '2/3 BHK'}, बजट {self.data.budget_range or 'किफायती'} का उल्लेख कर आगे बढ़ने को पूछें।"
                )
            return f"{base_rules}\nकार्य: परिचय दें, नाम पूछें।"

        elif self.step == CallStep.ASK_INTEREST:
            name_str = f" {self.data.user_name} जी" if self.data.user_name else ""
            return (
                f"{base_rules}\n"
                f"कार्य: विनम्रता से{name_str} का स्वागत कर पूछें कि क्या हैदराबाद में फ्लैट देख रहे हैं।"
            )

        elif self.step == CallStep.PITCH_AND_PROPERTY_MATCH:
            if self.data.location_rejected:
                return (
                    f"{base_rules}\n"
                    f"कार्य: उनसे कहें कि गचीबोवली के अलावा हमारे पास कोंडापुर, हाईटेक सिटी और फाइनेंशियल डिस्ट्रिक्ट में भी विकल्प हैं। उनसे अन्य पसंदीदा स्थान पूछें।"
                )
            if self.data.matched_property_name:
                return (
                    f"{base_rules}\n"
                    f"कार्य: {self.data.matched_property_name} पिच करें। बजट पूछें।"
                )
            return f"{base_rules}\nकार्य: गचीबोवली में 2/3 BHK बताएं। BHK और बजट पूछें।"

        elif self.step == CallStep.FLEXIBLE_SITE_VISIT:
            return (
                f"{base_rules}\n"
                f"कार्य: साइट विजिट के लिए पसंदीदा दिन और समय पूछें।"
            )

        elif self.step == CallStep.FINAL_RECONFIRMATION:
            bhk = self.data.bhk_preference or "2/3 BHK"
            budget = self.data.budget_range or "आपके बजट"
            day = self.data.visit_day or "तय दिन"
            time = self.data.visit_time or "तय समय"
            return (
                f"{base_rules}\n"
                f"कार्य: कहें: 'एक बार कन्फर्म कर लूँ — आप {bhk} देख रहे हैं, बजट {budget} है, साइट विजिट {day} को {time} बजे है। सही है?'"
            )

        elif self.step == CallStep.OFFER_ACCOUNT_CREATION:
            return (
                f"{base_rules}\n"
                f"कार्य: बुकिंग ट्रैकिंग के लिए मुफ्त अकाउंट बनाने की सहमति पूछें। व्हाट्सएप पर लिंक भेजने का जिक्र करें।"
            )

        elif self.step == CallStep.RESCHEDULE_OR_CANCEL:
            return (
                f"{base_rules}\n"
                f"कार्य: रीशेड्यूल के लिए नया दिन/समय पूछें।"
            )

        elif self.step == CallStep.QUALIFIED_CLOSE:
            return (
                f"{base_rules}\n"
                f"कार्य: धन्यवाद दें! स्लॉट बुकिंग और व्हाट्सएप पर स्थान/लिंक भेजने की पुष्टि करें।"
            )

        elif self.step == CallStep.HANDOFF_TO_HUMAN:
            return (
                f"{base_rules}\n"
                f"कार्य: बताएं कि वरिष्ठ विशेषज्ञ उन्हें तुरंत कॉल करेंगे।"
            )

        elif self.step == CallStep.NOT_INTERESTED:
            return f"{base_rules}\nकार्य: परेशान करने के लिए खेद जताएं, शुभ दिन कहें।"

        return base_rules

    # -------------------------------------------------------------------------
    # INTENT & SLOT EXTRACTOR
    # -------------------------------------------------------------------------
    def extract_slots_and_intent(self, user_text: str) -> tuple[str, Dict[str, Any]]:
        text = user_text.lower()
        slots = {}
        intent = "NEUTRAL"

        # Intent Detection
        words = text.split()
        if any(w in text for w in ["yes", "जी हाँ", "हाँ", "sure", "okay", "ठीक है", "जरूर"]):
            intent = "YES"
        elif any(w in words or w in text for w in ["no", "नहीं", "नॉट", "नहीं चाहिए", "don't"]):
            intent = "NO"
        elif any(w in text for w in ["confirm", "confirmed", "सही", "सही है", "correct"]):
            intent = "CONFIRMED"
        elif any(w in text for w in ["not interested", "इंटरेस्टेड नहीं", "डिस्टर्ब मत करो"]):
            intent = "NOT_INTERESTED"

        # Check for negation of Gachibowli location
        gachibowli_words = ["gachibowli", "gachi bowli", "gachi", "गचीबोवली", "गची बॉवली"]
        negation_words = ["nhi", "nahi", "no", "not", "नहीं", "nhi chiea", "nhi chaea", "nhi chahiye"]
        if any(gw in text for gw in gachibowli_words) and any(nw in text for nw in negation_words):
            intent = "AVOID_GACHIBOWLI"

        # Slot Extraction: BHK
        if "2" in text and ("bhk" in text or "बीएचके" in text or "2bhk" in text):
            slots["bhk"] = "2 BHK"
        elif "3" in text and ("bhk" in text or "बीएचके" in text or "3bhk" in text):
            slots["bhk"] = "3 BHK"
        elif "both" in text or "दोनों" in text:
            slots["bhk"] = "2 BHK & 3 BHK"

        # Slot Extraction: Budget
        budget_match = re.search(r"(\d+\s*(lakh|lakhs|laac|लाख|cr|crore|करोड़))", text, re.IGNORECASE)
        if budget_match:
            slots["budget"] = budget_match.group(0)
        elif any(w in text for w in ["40", "50", "60", "70", "80", "90", "पैंतीस", "चालीस", "पचास"]):
            slots["budget"] = user_text.strip()

        # Slot Extraction: Day
        days_map = {
            "sunday": "रविवार", "saturday": "शनिवार", "monday": "सोमवार",
            "tomorrow": "कल", "weekend": "इस वीकेंड", "आज": "आज", "कल": "कल",
            "रविवार": "रविवार", "शनिवार": "शनिवार", "सोमवार": "सोमवार", "मंडे": "सोमवार"
        }
        for k, v in days_map.items():
            if k in text:
                slots["day"] = v
                break

        # Slot Extraction: Time
        time_match = re.search(r"(\d+\s*(am|pm|बजे|o'clock))", text, re.IGNORECASE)
        if time_match:
            slots["time"] = time_match.group(0)
        elif any(w in text for w in ["morning", "evening", "afternoon", "सुबह", "शाम", "दोपहर"]):
            slots["time"] = user_text.strip()

        # Slot Extraction: Name (If in greeting state)
        if self.step in [CallStep.GREETING_AND_NAME, CallStep.GREETING_AND_RECOGNITION] and not self.data.user_name:
            clean_name = user_text.replace("मेरा नाम", "").replace("मैं", "").replace("हूँ", "").replace("है", "").strip()
            if clean_name:
                slots["name"] = clean_name

        return intent, slots

    # -------------------------------------------------------------------------
    # STATE TRANSITION LOGIC
    # -------------------------------------------------------------------------
    def transition(self, user_text: str, intent: str, extracted_slots: Dict[str, Any]):
        logger.info(f"⚡ [FSM STEP]: {self.step.name} | Input: '{user_text}' | Intent: '{intent}' | Slots: {extracted_slots}")

        # GLOBAL OVERRIDE 1: Human Escalation Trigger
        human_keywords = ["human", "agent", "expert", "manager", "loan", "legal", "discount", "negotiate", "transfer", "sell", "bechna", "bech", "बेचना", "बेच"]
        if any(kw in user_text.lower() for kw in human_keywords):
            self.data.human_escalation_reason = f"Asked question regarding: '{user_text}'"
            self.data.lead_score += 15
            self.step = CallStep.HANDOFF_TO_HUMAN
            return

        # GLOBAL OVERRIDE 2: Reschedule / Cancel Intent
        if "reschedule" in user_text.lower() or "change date" in user_text.lower() or "माफ़ कीजिये बदलना है" in user_text:
            self.step = CallStep.RESCHEDULE_OR_CANCEL
            return

        # GLOBAL OVERRIDE 3: Not Interested Intent
        if intent == "NOT_INTERESTED" or "not interested" in user_text.lower():
            self.step = CallStep.NOT_INTERESTED
            return

        # GLOBAL OVERRIDE 4: Avoid Gachibowli location / Location Rejection
        if intent == "AVOID_GACHIBOWLI" or (
            any(gw in user_text.lower() for gw in ["gachibowli", "gachi bowli", "gachi", "गचीबोवली", "गची बॉवली"])
            and any(nw in user_text.lower() for nw in ["nhi", "nahi", "no", "not", "नहीं", "nhi chiea", "nhi chaea", "nhi chahiye"])
        ):
            self.data.location_rejected = True
            self.data.preferred_location = "Other"
            self.data.lead_score += 15
            self.step = CallStep.PITCH_AND_PROPERTY_MATCH
            return

        # STEP-BY-STEP SEQUENTIAL TRANSITION LOGIC
        if self.step in [CallStep.GREETING_AND_NAME, CallStep.GREETING_AND_RECOGNITION]:
            if "name" in extracted_slots:
                self.data.user_name = extracted_slots["name"]
                self.step = CallStep.ASK_INTEREST
            elif self.data.is_returning_customer:
                self.step = CallStep.PITCH_AND_PROPERTY_MATCH
            else:
                self.step = CallStep.ASK_INTEREST

        elif self.step == CallStep.ASK_INTEREST:
            if intent in ["YES", "CONFIRMED"] or "देख रहा" in user_text:
                self.step = CallStep.PITCH_AND_PROPERTY_MATCH
            elif intent == "NO":
                self.data.location_rejected = True
                self.data.preferred_location = "Other"
                self.step = CallStep.PITCH_AND_PROPERTY_MATCH

        elif self.step == CallStep.PITCH_AND_PROPERTY_MATCH:
            if "bhk" in extracted_slots:
                self.data.bhk_preference = extracted_slots["bhk"]
            if "budget" in extracted_slots:
                self.data.budget_range = extracted_slots["budget"]

            if self.data.bhk_preference or self.data.budget_range:
                matched = self.db.match_property(self.data.bhk_preference or "2 BHK", self.data.budget_range or "75 Lakhs")
                if matched:
                    self.data.matched_property_id = matched["id"]
                    self.data.matched_property_name = matched["name"]
                self.data.lead_score += 25
                self.step = CallStep.FLEXIBLE_SITE_VISIT

        elif self.step in [CallStep.FLEXIBLE_SITE_VISIT, CallStep.RESCHEDULE_OR_CANCEL]:
            if "day" in extracted_slots:
                self.data.visit_day = extracted_slots["day"]
            if "time" in extracted_slots:
                self.data.visit_time = extracted_slots["time"]

            if self.data.visit_day or self.data.visit_time:
                self.data.lead_score += 30
                self.step = CallStep.FINAL_RECONFIRMATION

        elif self.step == CallStep.FINAL_RECONFIRMATION:
            if intent in ["YES", "CONFIRMED"] or "सही" in user_text:
                self.data.lead_score += 20
                self.step = CallStep.OFFER_ACCOUNT_CREATION
            elif intent == "NO" or "बदलना" in user_text:
                self.step = CallStep.FLEXIBLE_SITE_VISIT

        elif self.step == CallStep.OFFER_ACCOUNT_CREATION:
            if intent in ["YES", "CONFIRMED"] or "हाँ" in user_text or "sure" in user_text.lower():
                self.data.account_consent_given = True
                self.data.account_created = True
            self.step = CallStep.QUALIFIED_CLOSE
            self._trigger_post_call_automations_async_scheduled()

    # -------------------------------------------------------------------------
    # POST-CALL AUTOMATIONS & BACKEND INTEGRATIONS
    # -------------------------------------------------------------------------
    def _trigger_post_call_automations_async_scheduled(self):
        """Schedules post-call background jobs asynchronously to minimize turn response delay"""
        def handle_done(task):
            try:
                task.result()
            except asyncio.CancelledError:
                pass
            except Exception as e:
                logger.error(f"❌ [UNHANDLED EXCEPTION in post-call automations task]: {e}", exc_info=True)

        t = asyncio.create_task(self._trigger_post_call_automations_async())
        t.add_done_callback(handle_done)

    async def _trigger_post_call_automations_async(self):
        """Runs post-call background jobs concurrently"""
        try:
            self._calculate_lead_score_and_priority()
            await asyncio.gather(
                self._dispatch_whatsapp_and_sms_async(),
                self._sync_to_sales_dashboard_async()
            )
        except Exception as e:
            logger.error(f"Error in post call automations: {e}")

    async def _dispatch_whatsapp_and_sms_async(self):
        """Async wrapper for WhatsApp/SMS dispatch"""
        await asyncio.sleep(0.01) # Simulate non-blocking network I/O
        self._dispatch_whatsapp_and_sms()

    async def _sync_to_sales_dashboard_async(self):
        """Async wrapper for Sales/CRM dashboard sync"""
        await asyncio.sleep(0.01) # Simulate non-blocking network I/O
        self._sync_to_sales_dashboard()

    def _trigger_post_call_automations(self):
        """Runs post-call background jobs (Legacy Synchronous Method)"""
        self._calculate_lead_score_and_priority()
        self._dispatch_whatsapp_and_sms()
        self._sync_to_sales_dashboard()

    def _calculate_lead_score_and_priority(self):
        """Intelligent Lead Scoring Engine"""
        if self.data.visit_day and self.data.visit_time:
            self.data.priority = "HOT"
        elif self.data.budget_range:
            self.data.priority = "WARM"
        else:
            self.data.priority = "COLD"
            
        logger.info(f"📊 [LEAD SCORE]: {self.data.lead_score}/100 | Priority: {self.data.priority}")

    def _dispatch_whatsapp_and_sms(self):
        """WhatsApp/SMS Follow-up Engine"""
        logger.info(f"📱 Sending WhatsApp confirmation & secure login link to {self.data.phone_number}...")
        payload = {
            "to": self.data.phone_number,
            "template": "site_visit_confirmed",
            "vars": {
                "name": self.data.user_name or "Customer",
                "property": self.data.matched_property_name or "Vishnu Prime",
                "date_time": f"{self.data.visit_day} at {self.data.visit_time}",
                "secure_login_link": "https://portal.vishnuventures.in/auth/login?token=sec_token_9981"
            }
        }
        logger.info(f"📱 [WHATSAPP PAYLOAD DISPATCHED]: {payload}")

    def _sync_to_sales_dashboard(self):
        """CRM Sync & Conversation Intelligence"""
        crm_data = {
            "buyer_profile": {
                "name": self.data.user_name,
                "phone": self.data.phone_number,
                "budget": self.data.budget_range,
                "bhk": self.data.bhk_preference,
                "timeline": self.data.buying_timeline,
            },
            "visit_booking": f"{self.data.visit_day} {self.data.visit_time}",
            "lead_score": self.data.lead_score,
            "priority": self.data.priority,
            "account_created": self.data.account_created,
            "escalated_to_human": self.data.human_escalation_reason is not None,
            "escalation_reason": self.data.human_escalation_reason
        }
        logger.info(f"💾 [CRM DASHBOARD SYNC]: {crm_data}")
