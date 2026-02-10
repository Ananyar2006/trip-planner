"""
Lab-12: Agent Development using MCP and Cursor AI
Trip Planning Agent - Streamlit + LangChain

MCP-style flow: User prompt -> Agent (LLM) reasons and calls tools in sequence
-> Tools: extract params, weather, places, flights, hotels -> Agent synthesizes final plan.
"""

import os
import json
import re
from datetime import datetime
from typing import Optional

import streamlit as st
import requests
from dotenv import load_dotenv

from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

# Load environment variables for API keys
load_dotenv()

# ---------------------------------------------------------------------------
# Configuration: API keys (set in .env or Streamlit secrets)
# ---------------------------------------------------------------------------
OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY", "")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")  # For Gemini

# Mock mode when APIs are unavailable (clearly stated as per lab requirements)
USE_MOCK_WEATHER = not bool(OPENWEATHER_API_KEY)
USE_MOCK_PLACES = True   # Google Places not used; simulated data
USE_MOCK_FLIGHTS = True  # No flight API; mocked options
USE_MOCK_HOTELS = True   # No hotel API; mocked options


# =============================================================================
# LangChain Tools (MCP-style tool usage)
# Each tool is callable by the agent to gather information for the trip plan.
# =============================================================================

@tool
def extract_trip_params(user_prompt: str) -> str:
    """
    Extract destination city, month, and trip duration (number of days) from
    the user's natural language prompt. Call this first to get structured trip parameters.
    """
    # Simple regex-based extraction (can be replaced by LLM call for robustness)
    prompt_lower = user_prompt.lower()
    days = None
    for m in re.finditer(r"(\d+)\s*[-]?\s*day", prompt_lower):
        days = int(m.group(1))
        break
    if days is None:
        for m in re.finditer(r"(\d+)\s*days?", prompt_lower):
            days = int(m.group(1))
            break
    months = "january february march april may june july august september october november december".split()
    month = None
    for i, mo in enumerate(months):
        if mo in prompt_lower:
            month = mo
            break
    # Destination: remove common words and take a likely city (simplified)
    words = re.findall(r"[A-Za-z]+", user_prompt)
    stop = {"plan", "trip", "to", "in", "a", "day", "days", "may", "for"}
    candidate = []
    for w in words:
        if w.lower() not in stop and len(w) > 2:
            candidate.append(w)
    destination = " ".join(candidate[-2:]) if len(candidate) >= 2 else (candidate[0] if candidate else "Tokyo")
    result = {
        "destination": destination.strip(),
        "month": month or "May",
        "duration_days": days or 3,
    }
    return json.dumps(result)


@tool
def get_current_weather(city: str) -> str:
    """
    Fetch current weather for a city. Use OpenWeatherMap API if key is set;
    otherwise return mock data (as per lab: clearly mocked when API unavailable).
    """
    if USE_MOCK_WEATHER:
        return json.dumps({
            "city": city,
            "mock": True,
            "description": "Partly cloudy",
            "temp_c": 24,
            "humidity": 65,
            "wind_speed_kmh": 12,
        })
    url = "https://api.openweathermap.org/data/2.5/weather"
    params = {"q": city, "appid": OPENWEATHER_API_KEY, "units": "metric"}
    try:
        r = requests.get(url, params=params, timeout=10)
        if r.status_code != 200:
            return json.dumps({"error": f"API returned {r.status_code}", "city": city})
        d = r.json()
        return json.dumps({
            "city": d.get("name", city),
            "description": d.get("weather", [{}])[0].get("description", "N/A"),
            "temp_c": round(d.get("main", {}).get("temp", 0), 1),
            "humidity": d.get("main", {}).get("humidity"),
            "wind_speed_kmh": round(d.get("wind", {}).get("speed", 0) * 3.6, 1),
        })
    except Exception as e:
        return json.dumps({"error": str(e), "city": city})


@tool
def get_weather_forecast(city: str, days: int) -> str:
    """
    Fetch weather forecast for the next few days in a city. OpenWeatherMap 5-day
    forecast if key is set; otherwise mock data.
    """
    if USE_MOCK_WEATHER:
        forecast = []
        for i in range(min(days, 5)):
            forecast.append({
                "day": i + 1,
                "date": f"Day {i+1}",
                "description": "Partly cloudy" if i % 2 == 0 else "Sunny",
                "temp_min_c": 20 + i,
                "temp_max_c": 28 + i,
            })
        return json.dumps({"city": city, "mock": True, "forecast": forecast})
    url = "https://api.openweathermap.org/data/2.5/forecast"
    params = {"q": city, "appid": OPENWEATHER_API_KEY, "units": "metric", "cnt": min(days * 8, 40)}
    try:
        r = requests.get(url, params=params, timeout=10)
        if r.status_code != 200:
            return json.dumps({"error": f"API returned {r.status_code}", "city": city})
        d = r.json()
        forecast = []
        seen_dates = set()
        for item in d.get("list", [])[: days * 3]:
            dt = item.get("dt_txt", "")[:10]
            if dt in seen_dates:
                continue
            seen_dates.add(dt)
            forecast.append({
                "date": dt,
                "description": item.get("weather", [{}])[0].get("description", "N/A"),
                "temp_min_c": round(item.get("main", {}).get("temp_min", 0), 1),
                "temp_max_c": round(item.get("main", {}).get("temp_max", 0), 1),
            })
            if len(forecast) >= days:
                break
        return json.dumps({"city": city, "forecast": forecast})
    except Exception as e:
        return json.dumps({"error": str(e), "city": city})


@tool
def get_attractions(city: str, limit: int = 5) -> str:
    """
    Suggest top attractions for a city. Uses simulated data (Google Places API
    not integrated; mock as per lab requirements).
    """
    # Simulated attractions database for common cities (lab-friendly mock)
    MOCK_ATTRACTIONS = {
        "tokyo": [
            "Senso-ji Temple", "Shibuya Crossing", "Tokyo Skytree",
            "Meiji Shrine", "Imperial Palace", "Akihabara", "TeamLab Borderless",
        ],
        "udaipur": [
            "City Palace", "Lake Pichola", "Jag Mandir", "Monsoon Palace",
            "Jagdish Temple", "Fateh Sagar Lake", "Bagore Ki Haveli",
        ],
        "default": [
            "Historic Old Town", "Main Museum", "Central Park",
            "Famous Landmark", "Local Market",
        ],
    }
    key = city.lower().replace(" ", "")
    for k, v in MOCK_ATTRACTIONS.items():
        if k in key or key in k:
            return json.dumps({"city": city, "attractions": v[:limit], "mock": True})
    return json.dumps({
        "city": city,
        "attractions": MOCK_ATTRACTIONS["default"][:limit],
        "mock": True,
    })


# Flights and hotels are MOCKED (no real API; as per lab requirements)
@tool
def get_flight_options(destination: str, month: str, duration_days: int) -> str:
    """
    Get sample flight options to the destination. MOCKED: no real booking API;
    returns plausible options for display in the trip plan.
    """
    options = [
        {"airline": "SkyWays", "departure": "Morning", "price_usd": 420, "stops": "Direct"},
        {"airline": "Global Air", "departure": "Afternoon", "price_usd": 380, "stops": "1 stop"},
        {"airline": "Regional Express", "departure": "Evening", "price_usd": 350, "stops": "1 stop"},
    ]
    return json.dumps({
        "destination": destination,
        "month": month,
        "mock": True,
        "flights": options,
    })


@tool
def get_hotel_options(destination: str, duration_days: int) -> str:
    """
    Get sample hotel options at the destination. MOCKED: no real booking API;
    returns plausible options for the trip plan.
    """
    options = [
        {"name": "Grand Plaza Hotel", "rating": "4.5", "price_per_night_usd": 120, "type": "Luxury"},
        {"name": "Central Inn", "rating": "4.0", "price_per_night_usd": 75, "type": "Mid-range"},
        {"name": "Budget Stay Hostel", "rating": "3.5", "price_per_night_usd": 35, "type": "Budget"},
    ]
    return json.dumps({
        "destination": destination,
        "nights": duration_days,
        "mock": True,
        "hotels": options,
    })


def get_llm(provider: str, api_key: Optional[str] = None):
    """
    Return configured LLM: Gemini, Llama3, or Mistral (configurable as per lab).
    Raises ValueError if API key is required but not provided.
    """
    provider = (provider or "gemini").lower()
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        key = api_key or GOOGLE_API_KEY or os.getenv("GEMINI_API_KEY")
        if not key:
            raise ValueError(
                "Gemini API key required. Please set GOOGLE_API_KEY or GEMINI_API_KEY in .env file, "
                "or enter your API key in the sidebar."
            )
        return ChatGoogleGenerativeAI(
            model="gemini-2.0-flash",
            google_api_key=key,
            temperature=0.3,
        )
    if provider in ("llama", "llama3"):
        try:
            from langchain_ollama import ChatOllama
        except ImportError:
            from langchain_community.chat_models.ollama import ChatOllama
        return ChatOllama(model="llama3", temperature=0.3)
    if provider == "mistral":
        try:
            from langchain_ollama import ChatOllama
        except ImportError:
            from langchain_community.chat_models.ollama import ChatOllama
        return ChatOllama(model="mistral", temperature=0.3)
    raise ValueError(f"Unknown provider: {provider}. Use gemini, llama, or mistral.")


# Build list of tools for the agent
TOOLS = [
    extract_trip_params,
    get_current_weather,
    get_weather_forecast,
    get_attractions,
    get_flight_options,
    get_hotel_options,
]


def run_agent(user_prompt: str, provider: str, api_key: Optional[str] = None) -> str:
    """
    MCP-style agent flow:
    1. LLM receives user prompt and decides which tools to call (multi-step reasoning).
    2. We simulate tool use: parse LLM output for tool names/args, or we call tools in a fixed order
        and pass results back to LLM for synthesis.

    For lab simplicity we use a fixed tool sequence and let the LLM synthesize the final report.
    """
    llm = get_llm(provider, api_key)

    # Step 1: Extract trip parameters
    params_str = extract_trip_params.invoke({"user_prompt": user_prompt})
    try:
        params = json.loads(params_str)
    except json.JSONDecodeError:
        params = {"destination": "Tokyo", "month": "May", "duration_days": 3}

    destination = params.get("destination", "Tokyo")
    month = params.get("month", "May")
    days = int(params.get("duration_days", 3))

    # Step 2: Gather data via tools
    current_weather = get_current_weather.invoke({"city": destination})
    forecast = get_weather_forecast.invoke({"city": destination, "days": days})
    attractions = get_attractions.invoke({"city": destination, "limit": 7})
    flights = get_flight_options.invoke({"destination": destination, "month": month, "duration_days": days})
    hotels = get_hotel_options.invoke({"destination": destination, "duration_days": days})

    # Step 3: Ask LLM to generate the full trip plan (all required sections)
    system = """You are a travel planning assistant. Given the following structured data, write a complete trip plan in markdown with these exact sections:

1. **City's Cultural and Historical Significance**: One paragraph describing the city's culture and history.
2. **Travel Dates**: Suggested dates (e.g., "May 15–17, 2025" for a 3-day trip in May).
3. **Current Weather**: Summarize the current weather data provided.
4. **Weather Forecast**: Summarize the forecast for the trip days.
5. **Flight Options**: List the flight options in a short bullet list.
6. **Hotel Options**: List the hotel options in a short bullet list.
7. **Day-wise Trip Plan**: For each day, list morning, afternoon, and evening activities using the attractions and general advice. Be specific and practical.

Use the data provided below. If any field says "mock": true, you may mention that some options are sample suggestions. Write in clear, readable markdown with the section headers above."""

    user_content = f"""User request: {user_prompt}

Extracted parameters: {params_str}

Current weather: {current_weather}

Weather forecast: {forecast}

Attractions: {attractions}

Flight options: {flights}

Hotel options: {hotels}

Generate the complete trip plan with all 7 sections in markdown."""

    messages = [
        SystemMessage(content=system),
        HumanMessage(content=user_content),
    ]

    try:
        if hasattr(llm, "invoke"):
            response = llm.invoke(messages)
        else:
            response = llm(messages)
        if hasattr(response, "content"):
            return response.content
        return str(response)
    except Exception as e:
        error_msg = str(e)
        # Check if it's an API key issue
        is_api_key_error = (
            "API key" in error_msg.lower() or 
            "API_KEY" in error_msg or
            "INVALID_ARGUMENT" in error_msg or
            "expired" in error_msg.lower() or
            "invalid" in error_msg.lower()
        )
        
        if is_api_key_error:
            # Generate fallback plan using collected data
            return generate_fallback_plan(
                params, current_weather, forecast, attractions, flights, hotels, destination, month, days
            )
        else:
            # For other errors, still try fallback but mention the error
            fallback = generate_fallback_plan(
                params, current_weather, forecast, attractions, flights, hotels, destination, month, days
            )
            return f"**Note:** LLM unavailable ({error_msg[:100]}). Generated plan from collected data:\n\n{fallback}"


def generate_fallback_plan(params: dict, current_weather: str, forecast: str, 
                          attractions: str, flights: str, hotels: str,
                          destination: str, month: str, days: int) -> str:
    """
    Generate a trip plan from collected tool data when LLM is unavailable.
    This ensures the app works even if the API key is expired or invalid.
    """
    # Parse JSON data
    try:
        weather_data = json.loads(current_weather)
        forecast_data = json.loads(forecast)
        attractions_data = json.loads(attractions)
        flights_data = json.loads(flights)
        hotels_data = json.loads(hotels)
    except json.JSONDecodeError:
        return "Error parsing collected data."
    
    # City descriptions (fallback knowledge)
    city_descriptions = {
        "udaipur": "Udaipur, known as the 'City of Lakes' or 'Venice of the East', is a historic city in Rajasthan, India. Founded in 1559 by Maharana Udai Singh II, it's renowned for its beautiful lakes, palaces, and rich Rajput culture. The city's architecture reflects a blend of Rajasthani, Mughal, and European influences, making it a UNESCO World Heritage Site candidate. Udaipur's cultural significance lies in its preservation of traditional arts, music, and festivals, particularly the Mewar Festival and Gangaur Festival.",
        "tokyo": "Tokyo, Japan's bustling capital, is a fascinating blend of ancient tradition and cutting-edge modernity. Originally a small fishing village named Edo, it became the imperial capital in 1868. The city is home to historic temples like Senso-ji, the Imperial Palace, and traditional neighborhoods like Asakusa, alongside futuristic districts like Shibuya and Shinjuku. Tokyo's culture emphasizes harmony, respect, and innovation, reflected in its world-class cuisine, technology, and arts scene.",
    }
    
    dest_key = destination.lower().replace(" ", "")
    city_desc = city_descriptions.get(dest_key, 
        f"{destination} is a fascinating destination with rich cultural heritage and historical significance. "
        f"The city offers a unique blend of traditional and modern attractions, making it an ideal place to explore.")
    
    # Format weather
    weather_desc = f"{weather_data.get('description', 'N/A').title()}, {weather_data.get('temp_c', 'N/A')}°C"
    if weather_data.get('humidity'):
        weather_desc += f", Humidity: {weather_data['humidity']}%"
    
    # Format forecast
    forecast_list = forecast_data.get("forecast", [])
    forecast_lines = []
    for i, item in enumerate(forecast_list):
        label = item.get("date") or f"Day {item.get('day', i + 1)}"
        desc = (item.get("description") or "N/A").title()
        tmin = item.get("temp_min_c", "N/A")
        tmax = item.get("temp_max_c", "N/A")
        forecast_lines.append(f"- **{label}**: {desc}, {tmin}°C - {tmax}°C")
    forecast_text = "\n".join(forecast_lines)
    
    # Format flights
    flights_list = flights_data.get('flights', [])
    flights_text = "\n".join([
        f"- **{f.get('airline', 'N/A')}**: {f.get('departure', 'N/A')} departure, "
        f"${f.get('price_usd', 'N/A')}, {f.get('stops', 'N/A')}"
        for f in flights_list
    ])
    
    # Format hotels
    hotels_list = hotels_data.get('hotels', [])
    hotels_text = "\n".join([
        f"- **{h.get('name', 'N/A')}** ({h.get('type', 'N/A')}): "
        f"${h.get('price_per_night_usd', 'N/A')}/night, Rating: {h.get('rating', 'N/A')}/5"
        for h in hotels_list
    ])
    
    # Format attractions for day plan
    attrs_list = attractions_data.get('attractions', [])
    
    # Generate day-wise plan
    day_plan = ""
    for day in range(1, days + 1):
        if attrs_list:
            morning_idx = ((day - 1) * 2) % len(attrs_list)
            afternoon_idx = ((day - 1) * 2 + 1) % len(attrs_list)
            morning_attr = attrs_list[morning_idx]
            afternoon_attr = attrs_list[afternoon_idx] if len(attrs_list) > 1 else attrs_list[0]
        else:
            morning_attr = "City exploration"
            afternoon_attr = "Local market visit"
        evening_attr = "Dinner at local restaurant" if day == 1 else "Evening walk and relaxation"
        
        day_plan += f"""
**Day {day}:**
- **Morning**: Visit {morning_attr}
- **Afternoon**: Explore {afternoon_attr}
- **Evening**: {evening_attr}
"""
    
    # Calculate travel dates (simplified)
    year = datetime.now().year
    if month.lower() == "may":
        start_date = f"May 15, {year}"
        end_date = f"May {15 + days - 1}, {year}"
    else:
        start_date = f"{month.capitalize()} 15, {year}"
        end_date = f"{month.capitalize()} {15 + days - 1}, {year}"
    
    # Build complete plan
    plan = f"""## City's Cultural and Historical Significance

{city_desc}

## Travel Dates

**Suggested dates:** {start_date} to {end_date} ({days} days)

## Current Weather

**Current conditions in {destination}:** {weather_desc}

## Weather Forecast

{forecast_text}

## Flight Options

{flights_text}

*Note: Flight options are sample suggestions. Please check actual availability and prices with airlines.*

## Hotel Options

{hotels_text}

*Note: Hotel options are sample suggestions. Please verify availability and book through official channels.*

## Day-wise Trip Plan

{day_plan}

---

*Plan generated from collected data. Some information may be simulated for demonstration purposes.*
"""
    
    return plan


# =============================================================================
# Streamlit UI
# =============================================================================

st.set_page_config(page_title="Trip Planning Agent", page_icon="✈️", layout="wide")

st.title("Agent Development using MCP and Cursor AI")
st.markdown("**Trip Planning Agent** — LLM-based agent with LangChain tools (MCP-style multi-step reasoning and tool usage).")

# Sidebar: LLM and API key
with st.sidebar:
    st.header("Configuration")
    llm_provider = st.selectbox(
        "LLM Provider",
        ["gemini", "llama", "mistral"],
        index=0,
        help="Gemini (recommended), Llama3 or Mistral via Ollama",
    )
    api_key_input = st.text_input(
        "API Key" + (" (required)" if llm_provider == "gemini" else " (optional)"),
        value="",
        type="password",
        help="For Gemini: set GOOGLE_API_KEY in .env or enter here. Ollama needs no key.",
    )
    if llm_provider == "gemini" and not api_key_input and not GOOGLE_API_KEY:
        st.warning("⚠️ Gemini requires an API key. Get one from [Google AI Studio](https://makersuite.google.com/app/apikey)")
    st.caption("Mock data is used for weather (if no OpenWeather key), places, flights, and hotels.")

# Example prompts
st.subheader("Example prompts")
examples = [
    "Plan a 3-day trip to Tokyo in May",
    "Plan a 2-day trip to Udaipur in May",
]
for ex in examples:
    if st.button(ex, key=ex):
        st.session_state["prompt"] = ex
if "prompt" not in st.session_state:
    st.session_state["prompt"] = ""

user_input = st.text_area(
    "Describe your trip (destination, duration, month)",
    value=st.session_state["prompt"],
    height=80,
    placeholder="e.g. Plan a 3-day trip to Tokyo in May",
)

if st.button("Generate Trip Plan", type="primary"):
    if not user_input.strip():
        st.warning("Please enter a trip description.")
    else:
        try:
            with st.spinner("Agent is planning your trip (calling tools and LLM)..."):
                plan = run_agent(user_input.strip(), llm_provider, api_key_input or None)

            # Check if fallback plan was used
            is_fallback = plan.startswith("**Note:**") or "generated from collected data" in plan.lower()
            
            if is_fallback:
                st.warning("⚠️ **LLM unavailable** (API key expired/invalid). Generated plan using collected tool data.")
                st.info("💡 To use the LLM: Get a new API key from [Google AI Studio](https://makersuite.google.com/app/apikey) or switch to Ollama (Llama/Mistral).")
            else:
                st.success("Done! Here is your trip plan.")

            # Display with clear Streamlit headings/sections
            st.divider()
            st.markdown(plan)
        except ValueError as e:
            st.error(f"**Configuration Error:** {str(e)}")
            st.info(
                "💡 **Tips:**\n"
                "- For **Gemini**: Get a free API key from [Google AI Studio](https://makersuite.google.com/app/apikey)\n"
                "- For **Llama3/Mistral**: Install [Ollama](https://ollama.com) and run `ollama pull llama3` or `ollama pull mistral`\n"
                "- Or switch to a different LLM provider in the sidebar"
            )
        except Exception as e:
            st.error(f"**Error generating trip plan:** {str(e)}")
            st.exception(e)

        # Optional: show mock/API notice
        if USE_MOCK_WEATHER or USE_MOCK_FLIGHTS or USE_MOCK_HOTELS:
            with st.expander("Data sources (Lab note)"):
                lines = []
                if USE_MOCK_WEATHER:
                    lines.append("- **Weather**: Mock (set OPENWEATHER_API_KEY for real data).")
                else:
                    lines.append("- **Weather**: OpenWeatherMap API.")
                if USE_MOCK_PLACES:
                    lines.append("- **Attractions**: Simulated data (Google Places not used).")
                if USE_MOCK_FLIGHTS:
                    lines.append("- **Flights**: Mocked (no booking API).")
                if USE_MOCK_HOTELS:
                    lines.append("- **Hotels**: Mocked (no booking API).")
                st.markdown("\n".join(lines))

st.caption("Lab-12: MCP Agent — Trip Planner")
