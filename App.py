import os
import re
import json
import difflib
from urllib.parse import quote_plus
from pathlib import Path

import requests
import streamlit as st

# ------------------------------------------------------------
# K-E-N Entertainment Center — Streamlit Edition
# ------------------------------------------------------------
BASE_DIR = Path(__file__).parent
LOGO_PATH = BASE_DIR / "assets" / "ken_logo.webp"
WIKI_API = "https://en.wikipedia.org/w/api.php"
COMMONS_API = "https://commons.wikimedia.org/w/api.php"
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"

st.set_page_config(
    page_title="K-E-N | Entertainment Center",
    page_icon="ken_logo.png",
    layout="wide",
    initial_sidebar_state="expanded",
)

BG = "#100b1b"
PANEL = "#211832"
PANEL2 = "#2c2042"
PURPLE = "#a855f7"
GLOW = "#d08aff"
TEXT = "#f6efff"
MUTED = "#b9a9cb"

st.markdown(
    f"""
    <style>
      .stApp {{ background: {BG}; color: {TEXT}; }}
      [data-testid="stSidebar"] {{ background: #191329; border-right: 1px solid #4b2b68; }}
      [data-testid="stHeader"] {{ background: rgba(16,11,27,.92); }}
      h1,h2,h3,p,label,span {{ color: {TEXT}; }}
      .ken-sub {{ color: {MUTED}; letter-spacing: 2px; font-size: .78rem; }}
      .ken-line {{ height: 2px; background: linear-gradient(90deg,{PURPLE},{GLOW},{PURPLE}); margin: .4rem 0 1.1rem; }}
      div.stButton > button, div.stFormSubmitButton > button {{
        background: {PURPLE}; color: white; border: 0; border-radius: 7px;
        font-weight: 700; min-height: 2.55rem;
      }}
      div.stButton > button:hover, div.stFormSubmitButton > button:hover {{
        background: {GLOW}; color: #160d22; border: 0;
      }}
      div[data-baseweb="input"] > div, div[data-baseweb="textarea"] > div,
      div[data-baseweb="select"] > div {{
        background: {PANEL2}; border-color: #563778; color: {TEXT};
      }}
      .ken-card {{
        background: {PANEL}; border: 1px solid #39244e; border-radius: 12px;
        padding: 1rem 1.15rem; margin: .3rem 0 .8rem;
      }}
      .ken-small {{ color: {MUTED}; font-size: .88rem; }}
      a {{ color: #d08aff !important; }}
      [data-testid="stMetric"] {{ background: {PANEL}; padding: 12px; border-radius: 10px; }}
    </style>
    """,
    unsafe_allow_html=True,
)

# API key is supplied through Streamlit Cloud Secrets or local environment.
def get_secret(name: str, default: str = "") -> str:
    try:
        value = st.secrets.get(name, default)
        if value:
            return str(value).strip()
    except Exception:
        pass
    return os.getenv(name, default).strip()


GROQ_API_KEY = get_secret("GROQ_API_KEY")
GROQ_MODEL = get_secret("GROQ_MODEL", "openai/gpt-oss-120b")

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "KEN-Entertainment-Center/2.0 (Streamlit app)"})


def list_groq_models():
    """Return model IDs visible to this API key."""
    try:
        response = SESSION.get(
            "https://api.groq.com/openai/v1/models",
            headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
            timeout=25,
        )
        if response.status_code != 200:
            return []
        return [
            item.get("id", "")
            for item in response.json().get("data", [])
            if item.get("id")
        ]
    except (requests.RequestException, ValueError):
        return []


def groq_chat(messages, json_mode=False, temperature=0.65):
    if not GROQ_API_KEY:
        raise RuntimeError(
            "Groq API key missing hai. Local .streamlit/secrets.toml ya Streamlit Cloud "
            "Settings → Secrets mein GROQ_API_KEY add karein."
        )

    # Prefer the configured model if it is available to this key.
    # Older model IDs are automatically replaced with an available current model.
    available = list_groq_models()
    preferred = GROQ_MODEL
    fallback_order = [
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b",
        "qwen/qwen3.8-27b",
    ]
    if available:
        if preferred in available:
            candidates = [preferred] + [m for m in fallback_order if m in available and m != preferred]
        else:
            candidates = [m for m in fallback_order if m in available]
            if not candidates:
                candidates = available[:1]
    else:
        candidates = [preferred] + [m for m in fallback_order if m != preferred]

    last_detail = ""
    for model_id in candidates:
        payload = {
            "model": model_id,
            "messages": messages,
            "temperature": temperature,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        try:
            response = SESSION.post(
                GROQ_API_URL,
                headers={
                    "Authorization": f"Bearer {GROQ_API_KEY}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=75,
            )
        except requests.RequestException as exc:
            raise RuntimeError(f"Groq connection error: {exc}") from exc

        if response.status_code == 401:
            raise RuntimeError("Groq API key invalid hai. Streamlit Secrets mein GROQ_API_KEY check karein.")
        if response.status_code == 429:
            raise RuntimeError("Groq rate limit/quota reached. Kuch dair baad dobara try karein.")

        if response.status_code == 404:
            try:
                last_detail = response.json().get("error", {}).get("message", response.text)
            except ValueError:
                last_detail = response.text
            continue

        if response.status_code >= 400:
            try:
                detail = response.json().get("error", {}).get("message", response.text)
            except ValueError:
                detail = response.text
            raise RuntimeError(f"Groq API error {response.status_code}: {detail}")

        data = response.json()
        content = data["choices"][0]["message"]["content"]
        if not content:
            raise RuntimeError(f"Groq model {model_id} returned an empty response.")
        return content.strip()

    raise RuntimeError(
        "Groq ke available models mein se koi bhi request accept nahi kar raha. "
        "Groq Console mein API key/model access check karein. "
        f"Last model error: {last_detail}"
    )


def normalize_title(value: str) -> str:
    value = value.lower().replace("&", " and ")
    value = re.sub(r"[^a-z0-9]+", " ", value)
    ignored = {"the", "a", "an", "film", "movie", "video", "game"}
    return " ".join(word for word in value.split() if word not in ignored)


def title_match_score(query: str, title: str) -> float:
    q, t = normalize_title(query), normalize_title(title)
    if not q or not t:
        return 0.0
    if q == t:
        return 1.0
    ratio = difflib.SequenceMatcher(None, q, t).ratio()
    q_words, t_words = set(q.split()), set(t.split())
    overlap = len(q_words & t_words)
    coverage = overlap / max(1, len(q_words))
    precision = overlap / max(1, len(t_words))
    token_score = 0.78 * coverage + 0.22 * precision
    if q in t or t in q:
        token_score = max(token_score, 0.92)
    return max(ratio, token_score)


@st.cache_data(ttl=3600, show_spinner=False)
def wikipedia_search(query: str):
    params = {
        "action": "query",
        "format": "json",
        "generator": "search",
        "gsrsearch": query,
        "gsrlimit": 15,
        "prop": "pageimages|extracts|info",
        "piprop": "thumbnail",
        "pithumbsize": 850,
        "exintro": 1,
        "explaintext": 1,
        "exchars": 5500,
        "inprop": "url",
    }
    response = SESSION.get(WIKI_API, params=params, timeout=25)
    response.raise_for_status()
    pages = response.json().get("query", {}).get("pages", {})
    items = []
    for page in pages.values():
        items.append({
            "rank": page.get("index", 9999),
            "title": page.get("title", ""),
            "extract": page.get("extract", ""),
            "image": page.get("thumbnail", {}).get("source"),
            "url": page.get("fullurl", ""),
        })
    return sorted(items, key=lambda item: item["rank"])


@st.cache_data(ttl=3600, show_spinner=False)
def commons_image_search(query: str):
    terms = [f'"{query}" film poster', f'"{query}" movie poster', f'"{query}"']
    for term in terms:
        params = {
            "action": "query",
            "format": "json",
            "generator": "search",
            "gsrsearch": term,
            "gsrnamespace": 6,
            "gsrlimit": 12,
            "prop": "imageinfo",
            "iiprop": "url",
            "iiurlwidth": 850,
        }
        response = SESSION.get(COMMONS_API, params=params, timeout=25)
        response.raise_for_status()
        pages = response.json().get("query", {}).get("pages", {})
        candidates = []
        for page in pages.values():
            info = page.get("imageinfo", [])
            if not info:
                continue
            filename = page.get("title", "").replace("File:", "")
            score = title_match_score(query, filename)
            if "poster" in filename.lower() or "cover" in filename.lower():
                score += 0.12
            image_url = info[0].get("thumburl") or info[0].get("url")
            if image_url:
                candidates.append((score, image_url))
        if candidates:
            candidates.sort(key=lambda item: item[0], reverse=True)
            if candidates[0][0] >= 0.30:
                return candidates[0][1]
    return None


def find_media_page(query: str, category: str):
    terms = [f'"{query}"', f'"{query}" {category}', f"{query} {category}", query]
    unique = {}
    for term in terms:
        try:
            for item in wikipedia_search(term):
                unique.setdefault(item["title"].casefold(), item)
        except requests.RequestException:
            continue

    results = list(unique.values())
    if not results:
        raise RuntimeError("Search service unavailable ya koi result nahi mila. Internet check karein.")

    ranked = sorted(
        results,
        key=lambda item: (
            title_match_score(query, item["title"]),
            bool(item.get("image")),
            -item.get("rank", 9999),
        ),
        reverse=True,
    )
    chosen = ranked[0]
    score = title_match_score(query, chosen["title"])
    if score < 0.48:
        suggestions = "\n".join(f"• {item['title']}" for item in ranked[:5])
        raise LookupError(
            f'"{query}" ka exact ya close matching title nahi mila.\n\n'
            f"Possible results:\n{suggestions}\n\n"
            "Spelling check karein. K-E-N ne unrelated title show nahi kiya."
        )

    if not chosen.get("image"):
        try:
            chosen["image"] = commons_image_search(chosen["title"])
        except requests.RequestException:
            pass
    return chosen


def render_media_result(item, requested_title: str, kind: str):
    left, right = st.columns([1, 2.8], gap="large")
    with left:
        if item.get("image"):
            st.image(item["image"], use_container_width=True)
        else:
            st.info(f"{kind} poster / artwork available nahi mila.")
    with right:
        st.subheader(item["title"])
        st.caption(f"Requested: {requested_title}")
        st.write(item.get("extract") or "Is title ki detailed information available nahi mili.")
        if item.get("url"):
            st.markdown(f"[Open source article]({item['url']})")


def make_quiz(category: str, topic: str):
    prompt = (
        f"Create exactly 5 multiple-choice quiz questions specifically about {category}: {topic}. "
        "Use reliable, well-known facts and avoid uncertain trivia. "
        "Return JSON only in this exact shape: "
        '{"questions":[{"question":"...","options":["A","B","C","D"],'
        '"answer":0,"explanation":"..."}]}. '
        "Exactly four options per question. answer must be integer 0, 1, 2 or 3."
    )
    raw = groq_chat(
        [
            {"role": "system", "content": "You are a careful entertainment quiz creator. Return valid JSON only."},
            {"role": "user", "content": prompt},
        ],
        json_mode=True,
        temperature=0.55,
    )
    try:
        questions = json.loads(raw).get("questions", [])
    except json.JSONDecodeError as exc:
        raise RuntimeError("Groq ne valid quiz JSON return nahi kiya. Dobara try karein.") from exc
    if len(questions) != 5:
        raise RuntimeError("Quiz format invalid. Dobara try karein.")
    for question in questions:
        if len(question.get("options", [])) != 4 or question.get("answer") not in [0, 1, 2, 3]:
            raise RuntimeError("Quiz options/answer format invalid. Dobara try karein.")
    return questions


def show_header():
    left, right = st.columns([5, 1.15], vertical_alignment="center")
    with left:
        st.title("K-E-N | Entertainment Center")
        st.markdown('<div class="ken-sub">MOVIES • MUSIC • GAMES • AI</div>', unsafe_allow_html=True)
    with right:
        if LOGO_PATH.exists():
            st.image(str(LOGO_PATH), use_container_width=True)
        else:
            st.markdown("## ken_logo.png K-E-N")
    st.markdown('<div class="ken-line"></div>', unsafe_allow_html=True)


def movie_page():
    st.header("🎬 Movie Search")
    st.caption("Search a movie title to see its poster and available reference details.")
    with st.form("movie_search_form"):
        query = st.text_input("Movie name", placeholder="e.g. Spider-Man: Brand New Day")
        submitted = st.form_submit_button("Search Movie", use_container_width=True)
    if submitted:
        if not query.strip():
            st.warning("Movie ka naam enter karein.")
        else:
            try:
                with st.spinner("Searching exact movie title and poster..."):
                    item = find_media_page(query.strip(), "film movie")
                st.session_state.movie_result = (query.strip(), item)
            except LookupError as exc:
                st.session_state.movie_result = None
                st.warning(str(exc))
            except Exception as exc:
                st.error(str(exc))
    if st.session_state.get("movie_result"):
        requested, item = st.session_state.movie_result
        render_media_result(item, requested, "Movie")


def music_page():
    st.header("🎵 Music Search")
    st.caption("Search a song or artist and open matching YouTube results.")
    with st.form("music_search_form"):
        query = st.text_input("Song or artist", placeholder="e.g. Atif Aslam songs")
        submitted = st.form_submit_button("Search Music", use_container_width=True)
    if submitted:
        if not query.strip():
            st.warning("Song ya artist ka naam enter karein.")
        else:
            st.session_state.music_query = query.strip()
    song = st.session_state.get("music_query")
    if song:
        st.success(f"Selected: {song}")
        url = "https://www.youtube.com/results?search_query=" + quote_plus(song)
        st.link_button("▶ Search / Play on YouTube", url, use_container_width=True)


def game_page():
    st.header("🎮 Game Search")
    st.caption("Find a game, view available artwork, and get beginner guidance and company details.")
    with st.form("game_search_form"):
        query = st.text_input("Game name", placeholder="e.g. Minecraft")
        submitted = st.form_submit_button("Search Game", use_container_width=True)
    if submitted:
        if not query.strip():
            st.warning("Game ka naam enter karein.")
        else:
            try:
                with st.spinner("Searching game and preparing beginner guide..."):
                    item = find_media_page(query.strip(), "video game")
                    guide = groq_chat([
                        {
                            "role": "system",
                            "content": (
                                "You are K-E-N Game Guide. Use the supplied source only for factual "
                                "company/developer claims. If developer/publisher is not supported, "
                                "say it is not confirmed. Give beginner first steps as general guidance "
                                "and clearly label any advice that is not a verified walkthrough."
                            ),
                        },
                        {
                            "role": "user",
                            "content": (
                                f"Game title: {item['title']}\n"
                                f"Source: {item.get('extract', '')[:4500]}\n\n"
                                "Explain: short overview, developer/company (only if source supports it), "
                                "and 3 practical things a new player should do first."
                            ),
                        },
                    ])
                st.session_state.game_result = (query.strip(), item, guide)
            except LookupError as exc:
                st.session_state.game_result = None
                st.warning(str(exc))
            except Exception as exc:
                st.error(str(exc))
    if st.session_state.get("game_result"):
        requested, item, guide = st.session_state.game_result
        render_media_result(item, requested, "Game")
        st.markdown("### 🕹️ Beginner Guide & Company")
        st.markdown(guide)


def quiz_page():
    st.header("🧠 Entertainment Quizzes")
    st.caption("Movie, Music aur Game ke apne separate quizzes.")
    category = st.selectbox("Choose quiz category", ["Movie", "Music", "Game"])
    placeholder = {
        "Movie": "Enter movie name",
        "Music": "Enter song or artist name",
        "Game": "Enter game name",
    }[category]
    topic = st.text_input("Quiz topic", placeholder=placeholder, key="quiz_topic")
    if st.button("✨ Create Quiz", use_container_width=True):
        if not topic.strip():
            st.warning("Pehle movie, song ya game ka naam enter karein.")
        else:
            try:
                with st.spinner("Groq is preparing your quiz..."):
                    questions = make_quiz(category, topic.strip())
                st.session_state.quiz_data = {
                    "category": category,
                    "topic": topic.strip(),
                    "questions": questions,
                    "index": 0,
                    "score": 0,
                    "answers": {},
                    "finished": False,
                }
            except Exception as exc:
                st.error(str(exc))

    quiz = st.session_state.get("quiz_data")
    if not quiz:
        st.info("Choose a category and topic to start a quiz.")
        return

    st.markdown(f"### {quiz['category']} Quiz: {quiz['topic']}")
    if quiz["finished"]:
        st.success(f"Quiz complete! Your score: {quiz['score']}/5")
        if st.button("Start another quiz"):
            del st.session_state["quiz_data"]
            st.rerun()
        return

    index = quiz["index"]
    question = quiz["questions"][index]
    st.progress(index / 5, text=f"Question {index + 1} of 5")
    st.markdown(f"#### {question['question']}")
    choice = st.radio(
        "Choose your answer",
        question["options"],
        key=f"quiz_choice_{index}",
        index=None,
    )
    if st.button("Submit Answer", key=f"submit_quiz_{index}"):
        if choice is None:
            st.warning("Answer select karein.")
        else:
            selected = question["options"].index(choice)
            correct = selected == question["answer"]
            if correct:
                quiz["score"] += 1
            quiz["answers"][index] = {
                "correct": correct,
                "selected": choice,
                "right": question["options"][question["answer"]],
                "explanation": question.get("explanation", ""),
            }
            st.session_state.quiz_data = quiz
            st.rerun()

    answer = quiz["answers"].get(index)
    if answer:
        if answer["correct"]:
            st.success("Correct! " + answer["explanation"])
        else:
            st.error(f"Correct answer: {answer['right']}. {answer['explanation']}")
        if st.button("Next Question" if index < 4 else "See Result", key=f"next_quiz_{index}"):
            if index == 4:
                quiz["finished"] = True
            else:
                quiz["index"] += 1
            st.session_state.quiz_data = quiz
            st.rerun()


def ai_page():
    st.header("✨ K-E-N AI Assistant")
    st.caption("Movies, games, songs, artists, developers aur entertainment recommendations ke baare mein poochhein.")
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = [
            {
                "role": "assistant",
                "content": "Assalam-o-Alaikum! Main K-E-N AI hoon. Movies, games aur songs ke baare mein poochho. 💜",
            }
        ]
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    prompt = st.chat_input("Ask K-E-N about movies, games or songs...")
    if prompt:
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            try:
                with st.spinner("K-E-N is thinking..."):
                    messages = [{
                        "role": "system",
                        "content": (
                            "You are K-E-N AI Assistant, helpful with movies, video games, music, "
                            "songs, singers, developers and entertainment recommendations. "
                            "Reply in the user's language, including Roman Urdu. Be honest about uncertainty."
                        ),
                    }]
                    messages.extend(st.session_state.chat_history[-10:])
                    answer = groq_chat(messages)
                st.markdown(answer)
                st.session_state.chat_history.append({"role": "assistant", "content": answer})
            except Exception as exc:
                st.error(str(exc))


def main():
    if "movie_result" not in st.session_state:
        st.session_state.movie_result = None
    show_header()

    with st.sidebar:
        st.markdown("## 💜 K-E-N")
        st.caption("Entertainment Center")
        page = st.radio(
            "Navigation",
            ["Movie Search", "Music Search", "Game Search", "Quizzes", "K-E-N AI"],
            label_visibility="collapsed",
        )
        st.markdown("---")
        if GROQ_API_KEY:
            st.success("Groq API: Connected")
        else:
            st.warning("Groq API key not configured")
        st.caption("Powered by Groq • Streamlit")

    if page == "Movie Search":
        movie_page()
    elif page == "Music Search":
        music_page()
    elif page == "Game Search":
        game_page()
    elif page == "Quizzes":
        quiz_page()
    else:
        ai_page()


if __name__ == "__main__":
    main()
