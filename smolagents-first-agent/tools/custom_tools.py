import datetime
import pytz

from smolagents import tool


@tool
def get_current_time_in_timezone(timezone: str) -> str:
    """Get the current local date and time in a specified timezone.

    Args:
        timezone: A valid IANA timezone identifier, such as
                  'Asia/Kolkata', 'America/New_York', or 'Europe/London'.
    """
    try:
        tz = pytz.timezone(timezone)

        local_time = datetime.datetime.now(tz)

        return (
            f"Timezone: {timezone}\n"
            f"Local date and time: {local_time.strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"UTC offset: {local_time.strftime('%z')}"
        )

    except pytz.exceptions.UnknownTimeZoneError:
        return f"Invalid timezone: {timezone}. Please provide a valid IANA timezone."


@tool
def analyze_text(text: str) -> str:
    """Analyze text and return basic statistical information.

    Args:
        text: The input text that needs to be analyzed.
    """
    if not text.strip():
        return "Error: Input text cannot be empty."

    words = text.split()
    sentences = [s for s in text.replace("!", ".").replace("?", ".").split(".") if s.strip()]

    word_count = len(words)
    character_count = len(text)
    sentence_count = len(sentences)

    reading_time = max(1, round(word_count / 200))

    return (
        f"Text Analysis Results:\n"
        f"Word count: {word_count}\n"
        f"Character count: {character_count}\n"
        f"Sentence count: {sentence_count}\n"
        f"Estimated reading time: {reading_time} minute(s)"
    )
