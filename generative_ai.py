from groq import Groq

client = Groq(api_key="YOUR_GROQ_API_KEY_HERE")

def generate_itinerary(destination, risk_level, top_features, travel_purpose):
    if risk_level == "High":
        safety_note = "IMPORTANT: This is a HIGH RISK destination. Prioritize daytime activities only, include embassy contacts, avoid crowded areas at night."
    elif risk_level == "Medium":
        safety_note = "This is a MEDIUM RISK destination. Stay aware of surroundings and follow local safety guidelines."
    else:
        safety_note = "This is a LOW RISK destination. Enjoy your trip with standard precautions."

    prompt = """You are a professional travel planner for Pakistan.
Destination: """ + destination + """
Risk Level: """ + risk_level + """
Top Risk Factors: """ + top_features + """
Travel Purpose: """ + travel_purpose + """
Safety Note: """ + safety_note + """

Generate a detailed 5-day travel itinerary that includes:
- Day by day activities morning, afternoon and evening
- Recommended local food and restaurants
- Transport tips within the city
- Daily budget estimate in PKR
- Safety tips specific to this destination
- End with a one paragraph safety summary

Keep it practical and specific to Pakistan."""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=1000
    )
    return response.choices[0].message.content

if __name__ == "__main__":
    result = generate_itinerary(
        destination="Lahore",
        risk_level="Medium",
        top_features="high summer heat, moderate crime index",
        travel_purpose="Tourism"
    )
    print(result)
    print("Phase 5 complete!")
