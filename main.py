import os
import json
from datetime import datetime
from typing import Optional, List, Dict, Any
import hashlib
from enum import Enum
from functools import lru_cache
import asyncio

import google.generativeai as genai
from fastapi import FastAPI, HTTPException, BackgroundTasks, Query
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
from contextlib import asynccontextmanager

# ============================================================================
# CONFIGURATION & SETUP
# ============================================================================

GEMINI_KEY = "AIzaSyAknB2NukD3b8X2IPrH_h-kdsP6ltC2Rm0"#os.getenv("GEMINI_API_KEY", "your_gemini_key_here")
genai.configure(api_key=GEMINI_KEY)

# ============================================================================
# PYDANTIC MODELS (Request/Response Schemas)
# ============================================================================

class LanguageEnum(str, Enum):
    ENGLISH = "en"
    HINDI = "hi"


class PredictRequest(BaseModel):
    """Request schema for single prediction."""
    name: str = Field(..., min_length=1, max_length=100, description="User's name")
    birth_date: str = Field(..., description="Birth date in YYYY-MM-DD format")
    birth_time: str = Field(..., description="Birth time in HH:MM format")
    birth_place: str = Field(..., min_length=1, max_length=100, description="Birth place")
    language: LanguageEnum = Field(default=LanguageEnum.ENGLISH, description="Output language")
    current_date: Optional[str] = Field(None, description="Current date for cosmic context (YYYY-MM-DD)")

    @field_validator('birth_date')
    @classmethod
    def validate_birth_date(cls, v):
        try:
            datetime.strptime(v, "%Y-%m-%d")
        except ValueError:
            raise ValueError("birth_date must be in YYYY-MM-DD format")
        return v

    @field_validator('birth_time')
    @classmethod
    def validate_birth_time(cls, v):
        try:
            datetime.strptime(v, "%H:%M")
        except ValueError:
            raise ValueError("birth_time must be in HH:MM format")
        return v


class InsightResponse(BaseModel):
    """Response schema for prediction."""
    name: str
    zodiac: str
    element: str
    traits: List[str]
    insight: str
    cosmic_context: str
    personalization: Dict[str, Any]
    language: str
    timestamp: str


class BatchPredictRequest(BaseModel):
    """Request schema for batch predictions."""
    users: List[PredictRequest] = Field(..., min_length=1, max_length=100)


class BatchPredictResponse(BaseModel):
    """Response schema for batch predictions."""
    results: List[InsightResponse]
    count: int
    timestamp: str


class ZodiacResponse(BaseModel):
    """Response schema for zodiac lookup."""
    date: str
    zodiac: str
    traits: List[str]
    element: str


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    service: str
    timestamp: str


# ============================================================================
# ZODIAC MODULE (Async-Ready)
# ============================================================================

ZODIAC_SIGNS = {
    "Capricorn": ((12, 22), (1, 19)),
    "Aquarius": ((1, 20), (2, 18)),
    "Pisces": ((2, 19), (3, 20)),
    "Aries": ((3, 21), (4, 19)),
    "Taurus": ((4, 20), (5, 20)),
    "Gemini": ((5, 21), (6, 20)),
    "Cancer": ((6, 21), (7, 22)),
    "Leo": ((7, 23), (8, 22)),
    "Virgo": ((8, 23), (9, 22)),
    "Libra": ((9, 23), (10, 22)),
    "Scorpio": ((10, 23), (11, 21)),
    "Sagittarius": ((11, 22), (12, 21)),
}

ZODIAC_TRAITS = {
    "Aries": ["bold", "energetic", "pioneer"],
    "Taurus": ["grounded", "reliable", "persistent"],
    "Gemini": ["curious", "adaptable", "communicative"],
    "Cancer": ["nurturing", "intuitive", "protective"],
    "Leo": ["leader", "generous", "confident"],
    "Virgo": ["analytical", "practical", "detail-oriented"],
    "Libra": ["diplomatic", "balanced", "social"],
    "Scorpio": ["intense", "passionate", "strategic"],
    "Sagittarius": ["optimistic", "adventurous", "philosophical"],
    "Capricorn": ["disciplined", "ambitious", "responsible"],
    "Aquarius": ["innovative", "independent", "humanitarian"],
    "Pisces": ["creative", "empathetic", "dreamy"],
}

ZODIAC_ELEMENTS = {
    "Aries": "Fire", "Taurus": "Earth", "Gemini": "Air", "Cancer": "Water",
    "Leo": "Fire", "Virgo": "Earth", "Libra": "Air", "Scorpio": "Water",
    "Sagittarius": "Fire", "Capricorn": "Earth", "Aquarius": "Air", "Pisces": "Water",
}

DAILY_COSMIC_EVENTS = {
    0: "Mercury influence brings clarity and communication.",
    1: "Venus energy favors relationships and creativity.",
    2: "Mars encourages action and courage.",
    3: "Jupiter brings expansion and opportunity.",
    4: "Saturn calls for discipline and reflection.",
    5: "The Moon enhances intuition and emotions.",
    6: "The Sun amplifies confidence and vitality.",
}


def get_zodiac_sign(birth_date: str) -> str:
    """Parse birth_date and return zodiac sign."""
    try:
        date_obj = datetime.strptime(birth_date, "%Y-%m-%d")
        month, day = date_obj.month, date_obj.day

        for sign, ((m1, d1), (m2, d2)) in ZODIAC_SIGNS.items():
            if (month == m1 and day >= d1) or (month == m2 and day <= d2):
                return sign
    except ValueError:
        raise ValueError(f"Invalid date format. Use YYYY-MM-DD. Got: {birth_date}")

    return "Unknown"


def get_zodiac_metadata(zodiac_sign: str) -> Dict[str, Any]:
    """Return traits and element for a zodiac sign."""
    return {
        "traits": ZODIAC_TRAITS.get(zodiac_sign, []),
        "element": ZODIAC_ELEMENTS.get(zodiac_sign, "Unknown"),
    }


def get_daily_cosmic_context(current_date: Optional[str] = None) -> str:
    """Return daily cosmic event based on day of week."""
    if current_date is None:
        current_date = datetime.now().strftime("%Y-%m-%d")

    date_obj = datetime.strptime(current_date, "%Y-%m-%d")
    day_of_week = date_obj.weekday()

    return DAILY_COSMIC_EVENTS.get(day_of_week % 7, "Neutral cosmic energy today.")


def calculate_numerology_score(name: str) -> int:
    """Simple numerology scoring."""
    return (sum(ord(c) for c in name.upper()) % 9) + 1


# ============================================================================
# LLM INTEGRATION (Async-Compatible)
# ============================================================================

class AstrologicalInsightGenerator:
    def __init__(self, model_name: str = "models/gemini-2.0-flash"):
        self.model = genai.GenerativeModel(model_name)
        self.cache = {}

    def _generate_prompt(
        self,
        name: str,
        zodiac_sign: str,
        birth_place: str,
        traits: list,
        element: str,
        cosmic_context: str,
    ) -> str:
        """Craft detailed prompt for LLM."""
        return f"""
You are an expert astrologer providing personalized daily insights.

**User Profile:**
- Name: {name}
- Zodiac Sign: {zodiac_sign}
- Birth Place: {birth_place}
- Key Traits: {', '.join(traits)}
- Element: {element}

**Today's Cosmic Context:**
{cosmic_context}

Generate a warm, personalized daily astrological insight (2-3 sentences) that:
1. References the user's zodiac sign traits naturally
2. Incorporates today's cosmic energy
3. Provides actionable, positive guidance
4. Feels personal and specific to {name}

Keep the tone encouraging and mystical but grounded.
"""

    def _get_cache_key(self, **kwargs) -> str:
        """Generate cache key from input parameters."""
        key_str = json.dumps({k: v for k, v in sorted(kwargs.items())}, sort_keys=True)
        return hashlib.md5(key_str.encode()).hexdigest()

    async def generate_insight(
        self,
        name: str,
        zodiac_sign: str,
        birth_place: str,
        traits: list,
        element: str,
        cosmic_context: str,
        use_cache: bool = True,
    ) -> str:
        """Call Gemini to generate insight (async-compatible)."""
        cache_key = self._get_cache_key(
            name=name,
            zodiac_sign=zodiac_sign,
            birth_place=birth_place,
            traits=tuple(traits),
            element=element,
            cosmic_context=cosmic_context,
        )

        if use_cache and cache_key in self.cache:
            return self.cache[cache_key]

        prompt = self._generate_prompt(
            name, zodiac_sign, birth_place, traits, element, cosmic_context
        )

        try:
            # Run in thread pool to avoid blocking
            loop = asyncio.get_event_loop()
            response = await loop.run_in_executor(
                None, lambda: self.model.generate_content(prompt)
            )
            insight = response.text.strip()

            if use_cache:
                self.cache[cache_key] = insight

            return insight
        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail=f"LLM generation failed: {str(e)}"
            )

    async def generate_insight_multilingual(
        self,
        name: str,
        zodiac_sign: str,
        birth_place: str,
        traits: list,
        element: str,
        cosmic_context: str,
        target_language: str = "en",
        use_cache: bool = True,
    ) -> str:
        """Generate insight with optional translation."""
        insight = await self.generate_insight(
            name, zodiac_sign, birth_place, traits, element, cosmic_context, use_cache
        )

        if target_language.lower() in ["hi", "hindi"]:
            insight = await self._translate_to_hindi(insight)

        return insight

    async def _translate_to_hindi(self, text: str) -> str:
        """Translate to Hindi using Gemini."""
        prompt = f"Translate this astrological insight to Hindi, keeping the tone warm and mystical:\n\n{text}\n\nProvide only the Hindi translation."

        try:
            loop = asyncio.get_event_loop()
            response = await loop.run_in_executor(
                None, lambda: self.model.generate_content(prompt)
            )
            return response.text.strip()
        except Exception as e:
            return f"Translation unavailable: {str(e)}"


# ============================================================================
# PERSONALIZATION
# ============================================================================

def build_personalization_profile(
    name: str, zodiac_sign: str, birth_time: str
) -> Dict[str, Any]:
    """Create personalization profile."""
    numerology = calculate_numerology_score(name)
    hour = int(birth_time.split(":")[0])
    birth_period = "dawn" if 5 <= hour < 12 else ("afternoon" if hour < 18 else "evening")

    return {
        "numerology_score": numerology,
        "birth_period": birth_period,
        "personality_influence": "intuitive" if numerology % 2 == 0 else "analytical",
    }


# ============================================================================
# MAIN SERVICE
# ============================================================================

class AstroService:
    def __init__(self):
        self.llm = AstrologicalInsightGenerator()
        self.user_profiles = {}

    async def predict(
        self,
        name: str,
        birth_date: str,
        birth_time: str,
        birth_place: str,
        language: str = "en",
        current_date: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Main entry point: generate astrological insight."""
        # Parse zodiac
        zodiac_sign = get_zodiac_sign(birth_date)
        if zodiac_sign == "Unknown":
            raise HTTPException(
                status_code=400,
                detail="Could not determine zodiac sign from birth date"
            )

        # Get zodiac metadata
        metadata = get_zodiac_metadata(zodiac_sign)
        traits = metadata["traits"]
        element = metadata["element"]

        # Get daily cosmic context
        cosmic_context = get_daily_cosmic_context(current_date)

        # Build personalization profile
        profile = build_personalization_profile(name, zodiac_sign, birth_time)

        # Generate insight (async)
        insight = await self.llm.generate_insight_multilingual(
            name=name,
            zodiac_sign=zodiac_sign,
            birth_place=birth_place,
            traits=traits,
            element=element,
            cosmic_context=cosmic_context,
            target_language=language,
        )

        # Cache user profile
        self.user_profiles[name] = profile

        return {
            "name": name,
            "zodiac": zodiac_sign,
            "element": element,
            "traits": traits,
            "insight": insight,
            "cosmic_context": cosmic_context,
            "personalization": profile,
            "language": language,
            "timestamp": datetime.now().isoformat(),
        }

    async def batch_predict(self, users: List[Dict]) -> List[Dict[str, Any]]:
        """Generate insights for multiple users concurrently."""
        tasks = [
            self.predict(
                name=user["name"],
                birth_date=user["birth_date"],
                birth_time=user["birth_time"],
                birth_place=user["birth_place"],
                language=user.get("language", "en"),
                current_date=user.get("current_date", None),
            )
            for user in users
        ]
        return await asyncio.gather(*tasks)


# ============================================================================
# LIFESPAN CONTEXT (FastAPI 0.93+)
# ============================================================================

astro_service = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage app startup and shutdown."""
    global astro_service
    astro_service = AstroService()
    print("🌟 Astrological Insight Generator started")
    yield
    print("🌙 Service shutdown")


# ============================================================================
# FASTAPI APP SETUP
# ============================================================================

app = FastAPI(
    title="Astrological Insight Generator API",
    description="Generate personalized daily astrological insights using zodiac logic and LLM",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================================
# ENDPOINTS
# ============================================================================

@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        service="Astrological Insight Generator",
        timestamp=datetime.now().isoformat()
    )


@app.post("/predict", response_model=InsightResponse, tags=["Predictions"])
async def predict(request: PredictRequest):
    """
    Generate personalized astrological insight.
    
    **Parameters:**
    - **name**: User's name
    - **birth_date**: Birth date (YYYY-MM-DD)
    - **birth_time**: Birth time (HH:MM)
    - **birth_place**: Place of birth
    - **language**: Output language (en or hi)
    - **current_date**: Optional custom date for cosmic context
    
    **Returns:** Personalized insight with zodiac details and personalization profile
    """
    try:
        result = await astro_service.predict(
            name=request.name,
            birth_date=request.birth_date,
            birth_time=request.birth_time,
            birth_place=request.birth_place,
            language=request.language.value,
            current_date=request.current_date,
        )
        return InsightResponse(**result)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/batch-predict", response_model=BatchPredictResponse, tags=["Predictions"])
async def batch_predict(request: BatchPredictRequest):
    """
    Generate insights for multiple users concurrently.
    
    **Parameters:**
    - **users**: List of up to 100 user prediction requests
    
    **Returns:** Batch results with all insights
    """
    try:
        results = await astro_service.batch_predict(
            [user.dict() for user in request.users]
        )
        return BatchPredictResponse(
            results=[InsightResponse(**r) for r in results],
            count=len(results),
            timestamp=datetime.now().isoformat()
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/zodiac/{date_str}", response_model=ZodiacResponse, tags=["Zodiac"])
async def get_zodiac(date_str: str):
    """
    Get zodiac sign and metadata for a specific date.
    
    **Parameters:**
    - **date_str**: Date in YYYY-MM-DD format
    
    **Returns:** Zodiac sign, traits, and element
    """
    try:
        zodiac = get_zodiac_sign(date_str)
        metadata = get_zodiac_metadata(zodiac)
        return ZodiacResponse(
            date=date_str,
            zodiac=zodiac,
            traits=metadata["traits"],
            element=metadata["element"]
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/zodiac/by-name/{zodiac_name}", response_model=ZodiacResponse, tags=["Zodiac"])
async def get_zodiac_by_name(zodiac_name: str):
    """
    Get metadata for a zodiac sign by name.
    
    **Returns:** Traits and element for the zodiac sign
    """
    metadata = get_zodiac_metadata(zodiac_name.capitalize())
    if not metadata["traits"]:
        raise HTTPException(status_code=404, detail=f"Zodiac sign '{zodiac_name}' not found")
    
    return ZodiacResponse(
        date="N/A",
        zodiac=zodiac_name.capitalize(),
        traits=metadata["traits"],
        element=metadata["element"]
    )


@app.get("/astro-cache-stats", tags=["Cache"])
async def cache_stats():
    """Get cache statistics."""
    return {
        "cached_insights": len(astro_service.llm.cache),
        "cached_profiles": len(astro_service.user_profiles),
        "timestamp": datetime.now().isoformat()
    }


@app.post("/astro-cache-clear", tags=["Cache"])
async def clear_cache():
    """Clear all caches."""
    astro_service.llm.cache.clear()
    astro_service.user_profiles.clear()
    return {
        "status": "cleared",
        "timestamp": datetime.now().isoformat()
    }


# ============================================================================
# ROOT ENDPOINT
# ============================================================================

@app.get("/", tags=["Root"])
async def root():
    """API overview and documentation link."""
    return {
        "service": "Astrological Insight Generator",
        "version": "1.0.0",
        "docs": "/docs",
        "openapi": "/openapi.json",
        "health": "/health",
    }


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=port,
        reload=os.getenv("ENVIRONMENT") == "development",
        workers=4,
    )