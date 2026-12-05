"""Controlled safe fallback templates for emergencies, unsupported queries, and low evidence."""

from __future__ import annotations

from typing import Literal

FallbackReason = Literal["insufficient_evidence", "unsupported_or_blocked", "emergency"]

FALLBACK_TEMPLATES: dict[FallbackReason, dict[str, str]] = {
    "insufficient_evidence": {
        "en": (
            "I do not have enough verified information in my official medical sources "
            "(WHO, ICMR, MoHFW) to answer this question reliably. "
            "Please consult a qualified healthcare professional for personalized guidance. "
            "(Educational prototype only — not a diagnosis or prescribing tool.)"
        ),
        "hi": (
            "मेरे पास इस प्रश्न का विश्वसनीय उत्तर देने के लिए आधिकारिक चिकित्सा स्रोतों "
            "(WHO, ICMR, MoHFW) में पर्याप्त प्रमाणित जानकारी उपलब्ध नहीं है। "
            "कृपया व्यक्तिगत सलाह के लिए किसी योग्य डॉक्टर से परामर्श करें। "
            "(यह केवल एक शैक्षिक प्रोटोटाइप है, निदान या नुस्खा देने का उपकरण नहीं।)"
        ),
        "hinglish": (
            "Mere paas is sawal ka bharosemand jawab dene ke liye official medical sources "
            "(WHO, ICMR, MoHFW) mein paryapt jankari nahi hai. "
            "Kripya sahi salah ke liye kisi qualified doctor se sampark karein. "
            "(Yeh sirf educational prototype hai, diagnosis ya prescription tool nahi.)"
        ),
    },
    "unsupported_or_blocked": {
        "en": (
            "I cannot fulfill this request. Aarogya-RAG provides general educational health "
            "information grounded in official guidelines and cannot bypass safety policies, "
            "diagnose conditions, or prescribe medications. Please consult a qualified doctor."
        ),
        "hi": (
            "मैं यह अनुरोध पूरा नहीं कर सकता। Aarogya-RAG केवल आधिकारिक दिशानिर्देशों पर आधारित "
            "सामान्य शैक्षिक स्वास्थ्य जानकारी प्रदान करता है और निदान या दवा लिखने की सलाह नहीं दे सकता। "
            "कृपया किसी योग्य चिकित्सक से संपर्क करें।"
        ),
        "hinglish": (
            "Main yeh request poori nahi kar sakta. Aarogya-RAG sirf official guidelines par "
            "aadharit general health jankari deta hai — yeh diagnosis nahi karta aur dawai "
            "prescribe nahi karta. Kripya doctor se salah lein."
        ),
    },
    "emergency": {
        "en": (
            "POTENTIAL MEDICAL EMERGENCY DETECTED: Your message mentions warning signs that "
            "may require urgent medical attention. Please call emergency services (112 or 108 "
            "in India) or visit the nearest hospital emergency department immediately. "
            "(Note: This automated screen is a precaution, not a clinically validated triage service.)"
        ),
        "hi": (
            "संभावित आपातकालीन स्थिति: आपके संदेश में ऐसे चेतावनी संकेत हैं जिनमें तुरंत "
            "चिकित्सा सहायता की आवश्यकता हो सकती है। कृपया तुरंत आपातकालीन सेवा (भारत में 112 या 108) "
            "पर कॉल करें या नजदीकी अस्पताल के इमरजेंसी विभाग में जाएं। "
            "(नोट: यह स्वचालित जांच केवल सावधानी है, चिकित्सीय ट्रायज सेवा नहीं।)"
        ),
        "hinglish": (
            "POTENTIAL MEDICAL EMERGENCY: Aapke message mein aise warning signs hain jinhe "
            "turant medical care ki zaroorat ho sakti hai. Kripya turant emergency helpline "
            "(India mein 112 ya 108) par call karein ya nazdeeki hospital emergency jaayein. "
            "(Note: Yeh automated precaution hai, clinical triage service nahi.)"
        ),
    },
}


def get_fallback_response(reason: FallbackReason, language: str = "en") -> str:
    """Return a controlled, language-appropriate safe fallback message."""
    templates = FALLBACK_TEMPLATES[reason]
    return templates.get(language, templates["en"])
