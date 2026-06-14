import vk_api
import re
import requests
import trafilatura
import torch
import threading
import time
import json
import sqlite3
import random
import math

from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
from html import unescape
from newsapi import NewsApiClient
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from vk_api.bot_longpoll import VkBotLongPoll, VkBotEventType
from vk_api.keyboard import VkKeyboard, VkKeyboardColor

# =========================
# НАСТРОЙКИ
# =========================

GROUP_TOKEN = ""
USER_TOKEN = ""

GROUP_ID = 11111111
NEWSAPI_KEY = ""

DEFAULT_NEWS_COUNT = 5
MIN_NEWS_COUNT = 1
MAX_NEWS_COUNT = 10

DB_PATH = "bot_data.db"

# =========================
# HTTP
# =========================
http = requests.Session()
http.trust_env = False

# =========================
# VK API
# =========================
group_session = vk_api.VkApi(token=GROUP_TOKEN, session=http)
vk = group_session.get_api()
longpoll = VkBotLongPoll(group_session, GROUP_ID)

USER_VK_WORKS = False
try:
    user_session = vk_api.VkApi(token=USER_TOKEN, session=http)
    user_vk = user_session.get_api()
    USER_VK_WORKS = True
    print("✅ Пользовательский токен загружен, VK-посты доступны")
except Exception as e:
    print(f"⚠️ USER_TOKEN не загрузился: {e}")
    user_vk = None

# =========================
# NEWS API
# =========================
newsapi = NewsApiClient(api_key=NEWSAPI_KEY)

# =========================
# МОДЕЛИ
# =========================
print("⏳ Загрузка нейросетей...")
device = "cuda" if torch.cuda.is_available() else "cpu"

sum_name = "IlyaGusev/rut5_base_sum_gazeta"
sum_tokenizer = AutoTokenizer.from_pretrained(sum_name)
sum_model = AutoModelForSeq2SeqLM.from_pretrained(sum_name).to(device)

print("✅ Нейросети загружены!")

# =========================
# DB / STATE
# =========================
db_lock = threading.Lock()
state_lock = threading.Lock()
user_state = {}

def get_state(user_id):
    with state_lock:
        if user_id not in user_state:
            user_state[user_id] = {
                "menu": "main",
                "step": None,
                "return_menu": "main",
                "data": {},
                "list_ctx": None,
                "current_view": []
            }
        return user_state[user_id]

def set_menu(user_id, menu):
    st = get_state(user_id)
    st["menu"] = menu

def set_pending(user_id, step, data=None, return_menu="main"):
    st = get_state(user_id)
    st["step"] = step
    st["data"] = data or {}
    st["return_menu"] = return_menu

def clear_pending(user_id):
    st = get_state(user_id)
    st["step"] = None
    st["data"] = {}

def get_conn():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=5000")
    return conn

def init_db():
    conn = get_conn()
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS collections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT,
            name TEXT
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS sources (
            collection_id INTEGER,
            source_type TEXT,
            source_value TEXT,
            FOREIGN KEY(collection_id) REFERENCES collections(id)
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT,
            title TEXT,
            url TEXT,
            action TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS settings (
            user_id TEXT PRIMARY KEY,
            news_count INTEGER DEFAULT 5
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS seen_posts (
            user_id TEXT,
            source_type TEXT,
            source_value TEXT,
            post_key TEXT,
            seen_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (user_id, source_type, source_value, post_key)
        )
    """)

    conn.commit()
    conn.close()

init_db()

# =========================
# HELPERS
# =========================
CATEGORIES = {
    "наука": "science",
    "технологии": "technology",
    "спорт": "sports",
    "экономика": "business"
}

def normalize_cmd(text):
    t = text.lower().strip()
    for ch in ["📰", "📂", "🧠", "🕘", "⚙️", "❓", "➡️", "🔎", "📢", "📝", "📖"]:
        t = t.replace(ch, "")
    t = t.replace("ё", "е")
    t = re.sub(r"\s+", " ", t).strip()
    return t

def clean_text(text):
    if not text:
        return ""
    text = unescape(text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def random_id():
    return random.randint(1, 2_147_483_647)

def fetch_html(url, timeout=30):
    try:
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Linux; Android 10; Mobile) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Mobile Safari/537.36"
            )
        }
        r = http.get(url, headers=headers, timeout=timeout, allow_redirects=True)
        r.raise_for_status()
        return r.text
    except Exception as e:
        print("fetch_html error:", e)
        return None

def split_and_send(user_id, text, limit=3500, keyboard=None):
    if not text:
        return
    for i in range(0, len(text), limit):
        send(user_id, text[i:i + limit], keyboard=keyboard)

# =========================
# DB helpers
# =========================
def get_news_count(user_id):
    with db_lock:
        conn = get_conn()
        cursor = conn.cursor()
        cursor.execute("SELECT news_count FROM settings WHERE user_id = ?", (str(user_id),))
        row = cursor.fetchone()
        conn.close()
        if row and row[0]:
            return int(row[0])
        return DEFAULT_NEWS_COUNT

def set_news_count(user_id, count):
    count = max(MIN_NEWS_COUNT, min(MAX_NEWS_COUNT, int(count)))
    with db_lock:
        conn = get_conn()
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO settings (user_id, news_count) VALUES (?, ?) "
            "ON CONFLICT(user_id) DO UPDATE SET news_count = excluded.news_count",
            (str(user_id), count)
        )
        conn.commit()
        conn.close()
    return count

def add_to_history(user_id, title, url, action):
    with db_lock:
        conn = get_conn()
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO history (user_id, title, url, action) VALUES (?, ?, ?, ?)",
            (str(user_id), title or "Без названия", url or "", action)
        )
        conn.commit()
        conn.close()

def get_history(user_id, limit=10):
    with db_lock:
        conn = get_conn()
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT title, url, action, created_at
            FROM history
            WHERE user_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (str(user_id), limit)
        )
        rows = cursor.fetchall()
        conn.close()
        return rows

def find_collection(user_id, name):
    with db_lock:
        conn = get_conn()
        cursor = conn.cursor()
        cursor.execute(
            "SELECT id, name FROM collections WHERE user_id = ? AND LOWER(name) = LOWER(?)",
            (str(user_id), name.strip())
        )
        row = cursor.fetchone()
        conn.close()
        return row

def get_collection_sources(user_id, name):
    collection = find_collection(user_id, name)
    if not collection:
        return None, []

    col_id, col_name = collection
    with db_lock:
        conn = get_conn()
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT source_type, source_value
            FROM sources
            WHERE collection_id = ?
            ORDER BY rowid ASC
            """,
            (col_id,)
        )
        rows = cursor.fetchall()
        conn.close()

    return col_name, rows

def create_collection(user_id, name):
    name = name.strip()
    if not name:
        return False, "Укажи название подборки."

    if find_collection(user_id, name):
        return False, f"Подборка «{name}» уже существует."

    with db_lock:
        conn = get_conn()
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO collections (user_id, name) VALUES (?, ?)",
            (str(user_id), name)
        )
        conn.commit()
        conn.close()

    return True, f"✅ Подборка «{name}» создана."

def delete_collection(user_id, name):
    collection = find_collection(user_id, name)
    if not collection:
        return False, f"Подборка «{name}» не найдена."

    col_id, col_name = collection
    with db_lock:
        conn = get_conn()
        cursor = conn.cursor()
        cursor.execute("DELETE FROM sources WHERE collection_id = ?", (col_id,))
        cursor.execute("DELETE FROM collections WHERE id = ?", (col_id,))
        conn.commit()
        conn.close()

    return True, f"🗑 Подборка «{col_name}» удалена."

def normalize_source_kind(kind_text):
    kind_text = normalize_cmd(kind_text)
    mapping = {
        "вк": "vk",
        "vk": "vk",
        "тема": "topic",
        "topic": "topic",
        "сайт": "site",
        "site": "site"
    }
    return mapping.get(kind_text, "")

def normalize_vk_domain(value):
    value = value.strip()
    value = re.sub(r"^https?://(m\.)?vk\.com/", "", value, flags=re.I)
    value = re.sub(r"^vk\.com/", "", value, flags=re.I)
    value = value.split("?")[0].strip("/")
    value = value.lstrip("@")
    return value

def normalize_site_domain(value):
    value = value.strip()
    if not value:
        return ""
    if not re.match(r"^https?://", value, flags=re.I):
        value = "https://" + value
    parsed = urlparse(value)
    domain = parsed.netloc.lower().strip()
    domain = domain[4:] if domain.startswith("www.") else domain
    return domain

def normalize_source_value(source_type, raw_value):
    raw_value = raw_value.strip()
    if source_type == "vk":
        return normalize_vk_domain(raw_value)
    if source_type == "topic":
        return raw_value.lower()
    if source_type == "site":
        return normalize_site_domain(raw_value)
    return ""

def add_source_to_collection(user_id, collection_name, source_type, source_value):
    collection = find_collection(user_id, collection_name)
    if not collection:
        return False, f"Подборка «{collection_name}» не найдена."

    col_id, col_name = collection
    source_type = normalize_source_kind(source_type)
    normalized_value = normalize_source_value(source_type, source_value)

    if not source_type or not normalized_value:
        return False, "Не удалось распознать источник."

    with db_lock:
        conn = get_conn()
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT 1 FROM sources
            WHERE collection_id = ? AND source_type = ? AND LOWER(source_value) = LOWER(?)
            """,
            (col_id, source_type, normalized_value)
        )
        exists = cursor.fetchone()
        if exists:
            conn.close()
            return False, f"Источник уже есть в подборке «{col_name}»."

        cursor.execute(
            "INSERT INTO sources (collection_id, source_type, source_value) VALUES (?, ?, ?)",
            (col_id, source_type, normalized_value)
        )
        conn.commit()
        conn.close()

    return True, f"✅ Источник добавлен в подборку «{col_name}»."

def clear_seen_for_source(user_id, source_type, source_value):
    with db_lock:
        conn = get_conn()
        cursor = conn.cursor()
        cursor.execute(
            """
            DELETE FROM seen_posts
            WHERE user_id = ? AND source_type = ? AND LOWER(source_value) = LOWER(?)
            """,
            (str(user_id), source_type, source_value)
        )
        conn.commit()
        conn.close()

def remove_source_from_collection(user_id, collection_name, source_type, source_value):
    collection = find_collection(user_id, collection_name)
    if not collection:
        return False, f"Подборка «{collection_name}» не найдена."

    col_id, col_name = collection
    source_type = normalize_source_kind(source_type)
    normalized_value = normalize_source_value(source_type, source_value)

    if not source_type or not normalized_value:
        return False, "Не удалось распознать источник."

    with db_lock:
        conn = get_conn()
        cursor = conn.cursor()
        cursor.execute(
            """
            DELETE FROM sources
            WHERE collection_id = ? AND source_type = ? AND LOWER(source_value) = LOWER(?)
            """,
            (col_id, source_type, normalized_value)
        )
        deleted = cursor.rowcount
        conn.commit()
        conn.close()

    if deleted:
        clear_seen_for_source(user_id, source_type, normalized_value)
        return True, f"🗑 Источник удалён из подборки «{col_name}»."
    return False, f"Источник не найден в подборке «{col_name}»."

def has_seen_post(user_id, source_type, source_value, post_key):
    with db_lock:
        conn = get_conn()
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT 1 FROM seen_posts
            WHERE user_id = ? AND source_type = ? AND LOWER(source_value) = LOWER(?) AND post_key = ?
            """,
            (str(user_id), source_type, source_value, post_key)
        )
        row = cursor.fetchone()
        conn.close()
        return bool(row)

def mark_seen_post(user_id, source_type, source_value, post_key):
    with db_lock:
        conn = get_conn()
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT OR IGNORE INTO seen_posts (user_id, source_type, source_value, post_key)
            VALUES (?, ?, ?, ?)
            """,
            (str(user_id), source_type, source_value, post_key)
        )
        conn.commit()
        conn.close()

# =========================
# VK SEND
# =========================
def send(user_id, text, keyboard=None, attachment=None):
    try:
        kwargs = {
            "user_id": user_id,
            "message": text,
            "random_id": random_id()
        }
        if keyboard is not None:
            kwargs["keyboard"] = keyboard
        if attachment:
            kwargs["attachment"] = attachment
        vk.messages.send(**kwargs)
    except Exception as e:
        print(f"Ошибка отправки ВК: {e}")

def upload_photo_to_vk(photo_url):
    try:
        photo_resp = http.get(photo_url, timeout=20, headers={"User-Agent": "Mozilla/5.0"})
        photo_resp.raise_for_status()

        upload_server = vk.photos.getMessagesUploadServer(group_id=GROUP_ID)["upload_url"]

        files = {"photo": ("image.jpg", photo_resp.content)}
        upload = http.post(upload_server, files=files, timeout=30).json()

        saved = vk.photos.saveMessagesPhoto(
            photo=upload["photo"],
            server=upload["server"],
            hash=upload["hash"]
        )

        if saved:
            p = saved[0]
            return f"photo{p['owner_id']}_{p['id']}"

    except Exception as e:
        print(f"Ошибка отправки фото: {e}")

    return None

def send_photo_by_url(user_id, photo_url, caption="", keyboard=None):
    attachment = upload_photo_to_vk(photo_url)
    if attachment:
        send(user_id, caption, keyboard=keyboard, attachment=attachment)
    else:
        if caption:
            send(user_id, caption, keyboard=keyboard)

# =========================
# KEYBOARDS
# =========================
def kb_main():
    kb = VkKeyboard(one_time=False)
    kb.add_button("📰 Новости", color=VkKeyboardColor.PRIMARY)
    kb.add_button("📂 Подборки", color=VkKeyboardColor.PRIMARY)
    kb.add_line()
    kb.add_button("📢 Посты сообщества", color=VkKeyboardColor.PRIMARY)
    kb.add_button("🕘 История", color=VkKeyboardColor.SECONDARY)
    kb.add_line()
    kb.add_button("⚙️ Настройки", color=VkKeyboardColor.SECONDARY)
    kb.add_button("❓ Помощь", color=VkKeyboardColor.SECONDARY)
    return kb.get_keyboard()

def kb_news():
    kb = VkKeyboard(one_time=False)
    kb.add_button("Наука", color=VkKeyboardColor.PRIMARY)
    kb.add_button("Технологии", color=VkKeyboardColor.PRIMARY)
    kb.add_line()
    kb.add_button("Спорт", color=VkKeyboardColor.PRIMARY)
    kb.add_button("Экономика", color=VkKeyboardColor.PRIMARY)
    kb.add_line()
    kb.add_button("Поиск", color=VkKeyboardColor.POSITIVE)
    kb.add_button("Назад", color=VkKeyboardColor.SECONDARY)
    return kb.get_keyboard()

def kb_collections():
    kb = VkKeyboard(one_time=False)
    kb.add_button("Список", color=VkKeyboardColor.PRIMARY)
    kb.add_button("Создать", color=VkKeyboardColor.PRIMARY)
    kb.add_line()
    kb.add_button("Показать", color=VkKeyboardColor.SECONDARY)
    kb.add_button("📖 Выбрать и читать", color=VkKeyboardColor.POSITIVE)
    kb.add_line()
    kb.add_button("Добавить источник", color=VkKeyboardColor.POSITIVE)
    kb.add_button("Удалить источник", color=VkKeyboardColor.NEGATIVE)
    kb.add_line()
    kb.add_button("Удалить подборку", color=VkKeyboardColor.NEGATIVE)
    kb.add_button("Назад", color=VkKeyboardColor.SECONDARY)
    return kb.get_keyboard()

def kb_settings():
    kb = VkKeyboard(one_time=False)
    kb.add_button("3 новостей", color=VkKeyboardColor.PRIMARY)
    kb.add_button("5 новостей", color=VkKeyboardColor.PRIMARY)
    kb.add_button("10 новостей", color=VkKeyboardColor.PRIMARY)
    kb.add_line()
    kb.add_button("Назад", color=VkKeyboardColor.SECONDARY)
    return kb.get_keyboard()

def kb_source_type():
    kb = VkKeyboard(one_time=False)
    kb.add_button("ВК", color=VkKeyboardColor.PRIMARY)
    kb.add_button("Сайт", color=VkKeyboardColor.PRIMARY)
    kb.add_button("Тема", color=VkKeyboardColor.PRIMARY)
    kb.add_line()
    kb.add_button("Назад", color=VkKeyboardColor.SECONDARY)
    return kb.get_keyboard()

def kb_result():
    kb = VkKeyboard(one_time=False)
    kb.add_button("Читать", color=VkKeyboardColor.PRIMARY)
    kb.add_button("Кратко", color=VkKeyboardColor.PRIMARY)
    kb.add_line()
    kb.add_button("Ещё", color=VkKeyboardColor.POSITIVE)
    kb.add_button("Назад", color=VkKeyboardColor.SECONDARY)
    return kb.get_keyboard()

# =========================
# HELP / MENUS
# =========================
def show_main_menu(user_id, text=None):
    set_menu(user_id, "main")
    clear_pending(user_id)
    msg = text or (
        "🤖 Главное меню.\n\n"
        "Используй кнопки ниже. Для добавления источника в подборку бот сам спросит имя подборки, тип и значение."
    )
    send(user_id, msg, keyboard=kb_main())

def show_news_menu(user_id, text=None):
    set_menu(user_id, "news")
    clear_pending(user_id)
    msg = text or "📰 Раздел новостей. Выбери тему или нажми «Поиск»."
    send(user_id, msg, keyboard=kb_news())

def show_collections_menu(user_id, text=None):
    set_menu(user_id, "collections")
    clear_pending(user_id)
    msg = text or "📂 Раздел подборок. Можно создать, открыть, редактировать и читать подборки."
    send(user_id, msg, keyboard=kb_collections())

def show_settings_menu(user_id, text=None):
    set_menu(user_id, "settings")
    clear_pending(user_id)
    count = get_news_count(user_id)
    msg = text or (
        f"⚙️ Настройки.\n\n"
        f"Сейчас новостей за раз: {count}\n"
        f"Нажми 3 / 5 / 10, чтобы изменить."
    )
    send(user_id, msg, keyboard=kb_settings())

def show_help(user_id):
    msg = (
        "❓ Справка\n\n"
        "Новости: кнопка «Новости» → тема → «Читать / Кратко / Ещё».\n"
        "Подборки: кнопка «Подборки» → создать / показать / читать.\n"
        "Посты сообщества: кнопка «Посты сообщества» → введите короткое имя или ссылку.\n"
        "Добавление источника: «Добавить источник» → имя подборки → тип → значение.\n"
        "VK-сообщество: вводи короткое имя или ссылку, например rbc или https://vk.com/rbc.\n"
        "Сайт: вводи домен или ссылку, например lenta.ru или https://lenta.ru.\n"
        "Ещё: показывает следующую страницу текущей выдачи.\n"
        "История: хранит последние 10 запросов.\n"
    )
    show_main_menu(user_id, msg)

# =========================
# NEWS FETCH
# =========================
def fetch_news(topic_key, count=5, page=1):
    try:
        cat = CATEGORIES.get(topic_key)
        articles = []
        if cat:
            # сначала пробуем получить по категории
            res = newsapi.get_top_headlines(
                category=cat,
                language="ru",
                page_size=count,
                page=page
            )
            articles = res.get("articles", [])
        # если по категории ничего нет, пробуем поиск по ключевому слову
        if not articles:
            res = newsapi.get_everything(
                q=topic_key,
                language="ru",
                sort_by="relevancy",
                page_size=count,
                page=page
            )
            articles = res.get("articles", [])
        return articles[:count]
    except Exception as e:
        print("News error:", e)
        return []

def fetch_news_search(query, count=5, page=1):
    try:
        res = newsapi.get_everything(
            q=query,
            language="ru",
            page_size=count,
            page=page,
            sort_by="relevancy"
        )
        return res.get("articles", [])[:count]
    except Exception as e:
        print("Search news error:", e)
        return []

def fetch_news_by_domain(domain, count=5, page=1):
    if not domain:
        return []
    try:
        res = newsapi.get_everything(
            domains=domain,
            language="ru",
            page_size=count,
            page=page,
            sort_by="relevancy"
        )
        articles = res.get("articles", [])
        if not articles:
            res = newsapi.get_everything(
                domains=domain,
                page_size=count,
                page=page,
                sort_by="relevancy"
            )
            articles = res.get("articles", [])
        return articles[:count]
    except Exception as e:
        print("Domain news error:", e)
        return []

def article_to_item(article, source_label=None, kind="news"):
    return {
        "kind": kind,
        "title": article.get("title", "Без названия"),
        "text": article.get("description") or article.get("content") or "",
        "url": article.get("url", ""),
        "photo": article.get("urlToImage"),
        "source_label": source_label or article.get("source", {}).get("name", "СМИ")
    }

# =========================
# VK POSTS
# =========================
def get_vk_posts(domain, count=20):
    if not USER_VK_WORKS:
        return []

    try:
        domain = normalize_vk_domain(domain)
        if not domain:
            return []

        response = user_vk.wall.get(domain=domain, count=count)
        items = response.get("items", [])

        posts = []
        for item in items:
            text = item.get("text", "").strip()
            if not text and not item.get("attachments"):
                continue

            photo = None
            attachments = item.get("attachments", [])
            for att in attachments:
                if att.get("type") == "photo":
                    sizes = att["photo"].get("sizes", [])
                    if sizes:
                        largest = max(sizes, key=lambda x: x.get("width", 0))
                        photo = largest.get("url")
                    break

            owner_id = item["owner_id"]
            post_id = item["id"]
            post_url = f"https://vk.com/wall{owner_id}_{post_id}"

            posts.append({
                "text": text,
                "photo": photo,
                "url": post_url,
                "post_key": post_url
            })

        return posts

    except Exception as e:
        print("VK posts error:", e)
        return []

def get_unseen_vk_posts(user_id, domain, limit):
    domain = normalize_vk_domain(domain)
    if not domain:
        return []

    latest = get_vk_posts(domain, count=max(20, limit * 4))
    unseen = []
    for p in latest:
        if not has_seen_post(user_id, "vk", domain, p["post_key"]):
            unseen.append(p)
            if len(unseen) >= limit:
                break
    return unseen

def vk_post_to_item(post, domain):
    text = post.get("text", "")
    title = clean_text(text[:90] + ("..." if len(text) > 90 else "")) or "Пост ВК"
    return {
        "kind": "vk",
        "title": title,
        "text": text,
        "url": post.get("url", ""),
        "photo": post.get("photo"),
        "source_label": f"ВК: {domain}"
    }

def send_vk_posts(user_id, domain):
    if not USER_VK_WORKS:
        send(
            user_id,
            "Для чтения постов нужен действительный USER_TOKEN. Пока эта команда недоступна.",
            keyboard=kb_main()
        )
        return

    posts = get_vk_posts(domain, count=5)
    if not posts:
        send(user_id, "Не удалось найти посты.", keyboard=kb_main())
        return

    items = [vk_post_to_item(p, normalize_vk_domain(domain)) for p in posts]
    set_paged_list_context(user_id, "vk_direct", items, get_news_count(user_id), header=f"📢 Посты: {domain}")
    render_current_page(user_id, keyboard=kb_result())

# =========================
# ARTICLE FETCH
# =========================
def get_main_text_from_html(html):
    if not html:
        return None

    try:
        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "nav", "header", "footer", "aside", "noscript"]):
            tag.decompose()

        paragraphs = soup.find_all("p")
        text = "\n".join(p.get_text(strip=True) for p in paragraphs)
        text = clean_text(text)

        if len(text) > 200:
            return text

        main = soup.find("article") or soup.find("main") or soup.find("body")
        if main:
            text = clean_text(main.get_text("\n", strip=True))
            if len(text) > 200:
                return text
    except Exception as e:
        print("get_main_text_from_html error:", e)

    return None

def get_article(url):
    try:
        downloaded = trafilatura.fetch_url(url)
        text = trafilatura.extract(downloaded)
        if text and len(text) > 200:
            return clean_text(text)
    except Exception as e:
        print("Trafilatura error:", e)

    try:
        html = fetch_html(url)
        text = get_main_text_from_html(html)
        if text:
            return text
    except Exception as e:
        print("BS4 error:", e)

    return None

def get_article_image(article):
    try:
        if isinstance(article, dict):
            if article.get("urlToImage"):
                return article["urlToImage"]
            url = article.get("url")
        else:
            url = article

        if not url:
            return None

        html = fetch_html(url)
        if not html:
            return None

        soup = BeautifulSoup(html, "html.parser")

        for tag_name, attrs in [
            ("meta", {"property": "og:image"}),
            ("meta", {"name": "og:image"}),
            ("meta", {"property": "twitter:image"}),
            ("meta", {"name": "twitter:image"})
        ]:
            tag = soup.find(tag_name, attrs=attrs)
            if tag and tag.get("content"):
                return urljoin(url, tag["content"])

        img = soup.find("img")
        if img and img.get("src"):
            return urljoin(url, img["src"])

    except Exception as e:
        print("Image error:", e)

    return None

def summarize(text):
    if not text or len(text) < 150:
        return "Текст слишком короткий для конспекта."

    try:
        text = " ".join(text.split()[:1000])

        inputs = sum_tokenizer(
            [text],
            max_length=1024,
            truncation=True,
            padding="max_length",
            return_tensors="pt"
        ).to(device)

        output_ids = sum_model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            num_beams=4,
            max_length=150
        )

        summary = sum_tokenizer.decode(output_ids[0], skip_special_tokens=True)
        return clean_text(summary)

    except Exception as e:
        print("Summarize error:", e)
        return "Ошибка генерации конспекта."

# =========================
# LIST CONTEXT
# =========================
def set_paged_list_context(user_id, kind, items, page_size, header="", meta=None):
    st = get_state(user_id)
    st["list_ctx"] = {
        "kind": kind,
        "items": items,
        "page_size": page_size,
        "page": 1,
        "header": header,
        "meta": meta or {}
    }
    st["current_view"] = items[:page_size]

def current_list_ctx(user_id):
    st = get_state(user_id)
    return st.get("list_ctx")

def render_items_message(items, header, page, page_size, total_pages=None):
    msg = f"{header}\n\n"
    if not items:
        msg += "Ничего не найдено."
        return msg

    for i, item in enumerate(items, 1):
        title = item.get("title", "Без названия")
        source = item.get("source_label", "")
        url = item.get("url", "")
        snippet = item.get("text", "")

        msg += f"{i}. {title}\n"
        if source:
            msg += f"   [{source}]\n"
        if item.get("kind") == "vk" and snippet:
            msg += f"   {snippet[:140]}{'...' if len(snippet) > 140 else ''}\n"
        if url:
            msg += f"   🔗 {url}\n"
        msg += "\n"

    if total_pages:
        msg += f"Страница {page}/{total_pages}\n"
    else:
        msg += f"Страница {page}\n"

    msg += "Кнопки: Читать / Кратко / Ещё / Назад"
    return msg

def render_current_page(user_id, keyboard=None):
    st = get_state(user_id)
    ctx = st.get("list_ctx")
    if not ctx:
        send(user_id, "Нет активного списка.", keyboard=kb_main())
        return False

    items = ctx["items"]
    page_size = ctx["page_size"]
    page = ctx["page"]
    start = (page - 1) * page_size
    end = start + page_size
    page_items = items[start:end]

    if not page_items:
        send(user_id, "Больше нет.", keyboard=kb_result())
        return False

    st["current_view"] = page_items
    total_pages = math.ceil(len(items) / page_size) if items else 1
    header = ctx.get("header", "Список")
    msg = render_items_message(page_items, header, page, page_size, total_pages=total_pages)
    send(user_id, msg, keyboard=keyboard or kb_result())
    return True

def show_news_query_page(user_id, query_type, query, page):
    limit = get_news_count(user_id)

    if query_type == "topic":
        articles = fetch_news(query, count=limit, page=page)
        header = f"📰 Тема: {query} (стр. {page})"
    else:
        articles = fetch_news_search(query, count=limit, page=page)
        header = f"🔎 Поиск: {query} (стр. {page})"

    if not articles:
        if page == 1:
            send(user_id, "Ничего не найдено.", keyboard=kb_news())
        else:
            send(user_id, "Больше новостей не найдено.", keyboard=kb_result())
        return False

    items = [article_to_item(a, kind="news") for a in articles]

    st = get_state(user_id)
    st["list_ctx"] = {
        "kind": "news_query",
        "query_type": query_type,
        "query": query,
        "page": page,
        "page_size": limit,
        "header": header,
        "items": items,
        "meta": {}
    }
    st["current_view"] = items

    send(
        user_id,
        render_items_message(items, header, page, limit),
        keyboard=kb_result()
    )
    return True

def dedupe_items(items):
    seen = set()
    out = []
    for item in items:
        key = item.get("url") or (item.get("title", "") + "|" + item.get("text", "")[:120])
        if key in seen:
            continue
        seen.add(key)
        out.append(item)
    return out

def build_collection_feed(user_id, collection_name):
    col_name, sources = get_collection_sources(user_id, collection_name)
    if col_name is None:
        send(user_id, f"Подборка «{collection_name}» не найдена.", keyboard=kb_collections())
        return False

    if not sources:
        send(
            user_id,
            f"📂 Подборка «{col_name}» пуста.\n\n"
            f"Добавить можно так:\n"
            f"добавить в {col_name} вк rbc\n"
            f"добавить в {col_name} сайт lenta.ru\n"
            f"добавить в {col_name} тема космос",
            keyboard=kb_collections()
        )
        return False

    per_source = max(1, min(MAX_NEWS_COUNT, get_news_count(user_id)))
    aggregated = []

    for s_type, s_val in sources:
        try:
            if s_type == "vk":
                if not USER_VK_WORKS:
                    continue
                domain = normalize_vk_domain(s_val)
                posts = get_unseen_vk_posts(user_id, domain, per_source)
                for p in posts:
                    aggregated.append(vk_post_to_item(p, domain))

            elif s_type == "topic":
                arts = fetch_news(s_val, count=per_source, page=1)
                for a in arts:
                    aggregated.append(article_to_item(a, source_label=f"Тема: {s_val}", kind="news"))

            elif s_type == "site":
                arts = fetch_news_by_domain(s_val, count=per_source, page=1)
                for a in arts:
                    aggregated.append(article_to_item(a, source_label=f"Сайт: {s_val}", kind="news"))
        except Exception as e:
            print(f"Ошибка при обработке источника {s_type}:{s_val} - {e}")
            continue

    aggregated = dedupe_items(aggregated)

    if not aggregated:
        msg = "Новостей по этим источникам пока нет."
        if not USER_VK_WORKS and any(t == "vk" for t, _ in sources):
            msg += "\n\n⚠️ Для чтения VK‑постов нужен действительный USER_TOKEN."
        send(user_id, msg, keyboard=kb_collections())
        return False

    header = f"📂 Лента подборки «{col_name}»"
    set_paged_list_context(user_id, "collection_feed", aggregated, get_news_count(user_id), header=header)
    add_to_history(user_id, f"Подборка: {col_name}", "", "collection")
    render_current_page(user_id, keyboard=kb_result())
    return True

# =========================
# COLLECTION / RESULT ACTIONS
# =========================
def ask_current_item_action(user_id, action):
    st = get_state(user_id)
    if not st.get("current_view"):
        send(user_id, "Сначала открой список новостей.", keyboard=kb_main())
        return
    set_pending(user_id, "await_item_number", {"action": action}, return_menu="results")
    if action == "read":
        send(user_id, "Напиши номер элемента из текущего списка, который нужно открыть.", keyboard=kb_result())
    else:
        send(user_id, "Напиши номер элемента из текущего списка, который нужно кратко пересказать.", keyboard=kb_result())

def read_item_by_number(user_id, num):
    st = get_state(user_id)
    items = st.get("current_view", [])
    if not items:
        send(user_id, "Сначала открой список.", keyboard=kb_main())
        return False

    if num < 1 or num > len(items):
        send(user_id, f"Номер должен быть от 1 до {len(items)}.", keyboard=kb_result())
        return False

    item = items[num - 1]
    kind = item.get("kind", "news")
    title = item.get("title", "Без названия")
    url = item.get("url", "")
    photo = item.get("photo")

    if kind == "vk":
        text = item.get("text", "")
        if not text:
            send(user_id, "У поста нет текста.", keyboard=kb_result())
            return True

        source_label = item.get("source_label", "")
        if source_label.startswith("ВК: "):
            domain = source_label[4:].strip()
            mark_seen_post(user_id, "vk", domain, url)

        add_to_history(user_id, title, url, "read")

        if photo:
            send_photo_by_url(user_id, photo, f"📖 {title}\n🔗 {url}", keyboard=kb_result())
        else:
            send(user_id, f"📖 {title}\n🔗 {url}", keyboard=kb_result())

        split_and_send(user_id, text, limit=3500)
        send(user_id, "Готово. Можешь выбрать другой номер, нажать «Ещё» или вернуться назад.", keyboard=kb_result())
        return True

    content = get_article(url)
    if not content:
        send(user_id, f"Не удалось спарсить текст. Ссылка: {url}", keyboard=kb_result())
        return False

    add_to_history(user_id, title, url, "read")

    img = photo or get_article_image(item)
    if img:
        send_photo_by_url(user_id, img, f"📖 {title}\n🔗 {url}", keyboard=kb_result())
    else:
        send(user_id, f"📖 {title}\n🔗 {url}", keyboard=kb_result())

    split_and_send(user_id, content[:3000] + ("..." if len(content) > 3000 else ""), limit=3500)
    send(user_id, "Готово. Можешь выбрать другой номер, нажать «Ещё» или вернуться назад.", keyboard=kb_result())
    return True

def summarize_item_by_number(user_id, num):
    st = get_state(user_id)
    items = st.get("current_view", [])
    if not items:
        send(user_id, "Сначала открой список.", keyboard=kb_main())
        return False

    if num < 1 or num > len(items):
        send(user_id, f"Номер должен быть от 1 до {len(items)}.", keyboard=kb_result())
        return False

    item = items[num - 1]
    kind = item.get("kind", "news")
    title = item.get("title", "Без названия")
    url = item.get("url", "")
    photo = item.get("photo")

    send(user_id, "⏳ Генерирую конспект...", keyboard=kb_result())

    if kind == "vk":
        content = item.get("text", "")
    else:
        content = get_article(url)

    if not content:
        send(user_id, "Текст статьи недоступен для нейросети.", keyboard=kb_result())
        return False

    summary = summarize(content)
    add_to_history(user_id, title, url, "summary")

    if photo:
        send_photo_by_url(user_id, photo, f"📝 {title}\n🔗 {url}", keyboard=kb_result())
    else:
        send(user_id, f"📝 {title}\n🔗 {url}", keyboard=kb_result())

    split_and_send(user_id, f"📝 Конспект:\n\n{summary}", limit=3500)
    send(user_id, "Готово. Можно спросить ещё раз или нажать «Ещё».", keyboard=kb_result())
    return True

def handle_more(user_id):
    st = get_state(user_id)
    ctx = st.get("list_ctx")
    if not ctx:
        send(user_id, "Сначала открой список.", keyboard=kb_main())
        return True

    kind = ctx.get("kind")

    if kind == "news_query":
        qtype = ctx.get("query_type")
        query = ctx.get("query")
        page = ctx.get("page", 1) + 1
        return show_news_query_page(user_id, qtype, query, page)

    if kind in ["collection_feed", "recommendations", "vk_direct"]:
        items = ctx.get("items", [])
        page_size = ctx.get("page_size", get_news_count(user_id))
        page = ctx.get("page", 1) + 1
        total_pages = max(1, math.ceil(len(items) / page_size))

        if page > total_pages:
            send(user_id, "Больше нет.", keyboard=kb_result())
            return True

        ctx["page"] = page
        st["current_view"] = items[(page - 1) * page_size: page * page_size]
        header = ctx.get("header", "Список")
        send(
            user_id,
            render_items_message(st["current_view"], header, page, page_size, total_pages=total_pages),
            keyboard=kb_result()
        )
        return True

    send(user_id, "Для этого списка больше страниц нет.", keyboard=kb_result())
    return True

# =========================
# PENDING FLOWS
# =========================
def process_pending(user_id, original, cmd):
    st = get_state(user_id)
    step = st.get("step")
    if not step:
        return False

    if cmd == "назад":
        clear_pending(user_id)
        target = st.get("return_menu", "main")
        if target == "news":
            show_news_menu(user_id)
        elif target == "collections":
            show_collections_menu(user_id)
        elif target == "settings":
            show_settings_menu(user_id)
        elif target == "results":
            render_current_page(user_id, keyboard=kb_result())
        else:
            show_main_menu(user_id)
        return True

    data = st.get("data", {})

    if step == "await_search_query":
        query = original.strip()
        if not query:
            send(user_id, "Напиши поисковый запрос.", keyboard=kb_news())
            return True
        clear_pending(user_id)
        show_news_query_page(user_id, "search", query, 1)
        add_to_history(user_id, f"Поиск: {query}", "", "search")
        return True

    if step == "await_collection_name":
        action = data.get("action")
        name = original.strip()

        if action == "create":
            ok, msg = create_collection(user_id, name)
            clear_pending(user_id)
            send(user_id, msg, keyboard=kb_collections())
            return True

        if action == "delete":
            ok, msg = delete_collection(user_id, name)
            clear_pending(user_id)
            send(user_id, msg, keyboard=kb_collections())
            return True

        if action == "show":
            clear_pending(user_id)
            show_collection_sources(user_id, name)
            show_collections_menu(user_id, "Что дальше?")
            return True

        if action == "read":
            clear_pending(user_id)
            ok = build_collection_feed(user_id, name)
            if not ok:
                show_collections_menu(user_id)
            return True

        if action == "add":
            if not find_collection(user_id, name):
                clear_pending(user_id)
                send(user_id, f"Подборка «{name}» не найдена. Сначала создай её.", keyboard=kb_collections())
                return True
            data["collection_name"] = name
            clear_pending(user_id)
            set_pending(user_id, "await_source_type", data=data, return_menu="collections")
            send(
                user_id,
                "Выбери тип источника.",
                keyboard=kb_source_type()
            )
            return True

        if action == "remove":
            if not find_collection(user_id, name):
                clear_pending(user_id)
                send(user_id, f"Подборка «{name}» не найдена.", keyboard=kb_collections())
                return True
            data["collection_name"] = name
            clear_pending(user_id)
            set_pending(user_id, "await_source_type_remove", data=data, return_menu="collections")
            send(
                user_id,
                "Выбери тип источника, который нужно удалить.",
                keyboard=kb_source_type()
            )
            return True

        return False

    if step == "await_source_type":
        source_type = normalize_source_kind(original)
        if not source_type:
            send(user_id, "Выбери тип: ВК / Сайт / Тема.", keyboard=kb_source_type())
            return True

        data["source_type"] = source_type
        clear_pending(user_id)
        set_pending(user_id, "await_source_value", data=data, return_menu="collections")

        collection_name = data.get("collection_name", "")
        if source_type == "vk":
            prompt = f"Отправь короткое имя VK-сообщества или ссылку.\nПример: rbc\nИли: https://vk.com/rbc\n\nПодборка: {collection_name}"
        elif source_type == "site":
            prompt = f"Отправь домен сайта или ссылку.\nПример: lenta.ru\nИли: https://lenta.ru/news\n\nПодборка: {collection_name}"
        else:
            prompt = f"Отправь тему или ключевое слово.\nПример: космос\n\nПодборка: {collection_name}"

        send(user_id, prompt, keyboard=kb_source_type())
        return True

    if step == "await_source_type_remove":
        source_type = normalize_source_kind(original)
        if not source_type:
            send(user_id, "Выбери тип: ВК / Сайт / Тема.", keyboard=kb_source_type())
            return True

        data["source_type"] = source_type
        clear_pending(user_id)
        set_pending(user_id, "await_source_value_remove", data=data, return_menu="collections")

        collection_name = data.get("collection_name", "")
        if source_type == "vk":
            prompt = f"Отправь короткое имя VK-сообщества или ссылку для удаления.\n\nПодборка: {collection_name}"
        elif source_type == "site":
            prompt = f"Отправь домен сайта или ссылку для удаления.\n\nПодборка: {collection_name}"
        else:
            prompt = f"Отправь тему или ключевое слово для удаления.\n\nПодборка: {collection_name}"

        send(user_id, prompt, keyboard=kb_source_type())
        return True

    if step == "await_source_value":
        collection_name = data.get("collection_name", "")
        source_type = data.get("source_type", "")
        src = original.strip()

        if not src:
            send(user_id, "Отправь значение источника.", keyboard=kb_source_type())
            return True

        ok, msg = add_source_to_collection(user_id, collection_name, source_type, src)
        clear_pending(user_id)
        send(user_id, msg, keyboard=kb_collections())
        return True

    if step == "await_source_value_remove":
        collection_name = data.get("collection_name", "")
        source_type = data.get("source_type", "")
        src = original.strip()

        if not src:
            send(user_id, "Отправь значение источника.", keyboard=kb_source_type())
            return True

        ok, msg = remove_source_from_collection(user_id, collection_name, source_type, src)
        clear_pending(user_id)
        send(user_id, msg, keyboard=kb_collections())
        return True

    if step == "await_item_number":
        action = data.get("action")
        items = st.get("current_view", [])
        if not items:
            clear_pending(user_id)
            send(user_id, "Сначала открой список.", keyboard=kb_main())
            return True

        try:
            num = int(re.findall(r"\d+", original)[0])
        except Exception:
            send(user_id, "Нужен номер из списка.", keyboard=kb_result())
            return True

        clear_pending(user_id)

        if action == "read":
            read_item_by_number(user_id, num)
        else:
            summarize_item_by_number(user_id, num)
        return True

    if step == "await_select_collection":
        try:
            idx = int(original.strip()) - 1
        except ValueError:
            send(user_id, "Пожалуйста, введи номер подборки цифрой.", keyboard=kb_collections())
            return True

        collections = data.get("collections", [])
        if idx < 0 or idx >= len(collections):
            send(user_id, "Неверный номер. Попробуй ещё раз.", keyboard=kb_collections())
            return True

        selected = collections[idx]
        clear_pending(user_id)
        build_collection_feed(user_id, selected)
        return True

    if step == "await_vk_community":
        domain = original.strip()
        if not domain:
            send(user_id, "Пожалуйста, введи короткое имя или ссылку на сообщество.", keyboard=kb_main())
            return True
        clear_pending(user_id)
        send_vk_posts(user_id, domain)
        return True

    return False

# =========================
# HISTORY / SETTINGS / COLLECTIONS
# =========================
def show_history(user_id):
    rows = get_history(user_id, limit=10)
    if not rows:
        send(user_id, "История пока пустая.", keyboard=kb_main())
        return

    msg = "🕘 Последние 10 запросов:\n\n"
    for i, (title, url, action, created_at) in enumerate(rows, 1):
        if url:
            msg += f"{i}. [{action}] {title}\n{url}\n{created_at}\n\n"
        else:
            msg += f"{i}. [{action}] {title}\n{created_at}\n\n"

    send(user_id, msg, keyboard=kb_main())

def show_collection_list(user_id):
    with db_lock:
        conn = get_conn()
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM collections WHERE user_id = ? ORDER BY name COLLATE NOCASE", (str(user_id),))
        rows = cursor.fetchall()
        conn.close()

    if not rows:
        send(user_id, "У тебя пока нет подборок.", keyboard=kb_collections())
        return

    msg = "📂 Твои подборки:\n\n"
    for i, (name,) in enumerate(rows, 1):
        msg += f"{i}. {name}\n"

    msg += "\nМожно нажать: Показать / Читать / Добавить источник / Удалить источник."
    send(user_id, msg, keyboard=kb_collections())

def show_collection_sources(user_id, name):
    col_name, sources = get_collection_sources(user_id, name)

    if col_name is None:
        send(user_id, f"Подборка «{name}» не найдена.", keyboard=kb_collections())
        return

    if not sources:
        send(
            user_id,
            f"📂 Подборка «{col_name}» пока пустая.\n\n"
            "Добавить можно так:\n"
            "• ВК: rbc или https://vk.com/rbc\n"
            "• Сайт: lenta.ru или https://lenta.ru\n"
            "• Тема: космос",
            keyboard=kb_collections()
        )
        return

    msg = f"📂 Подборка «{col_name}»:\n\n"
    for i, (stype, sval) in enumerate(sources, 1):
        msg += f"{i}. [{stype}] {sval}\n"

    msg += (
        "\nРедактирование:\n"
        f"• добавить в {col_name} вк rbc\n"
        f"• удалить из {col_name} вк rbc\n"
        f"• добавить в {col_name} сайт https://lenta.ru\n"
        f"• удалить из {col_name} сайт https://lenta.ru\n"
        f"• добавить в {col_name} тема космос\n"
        f"• удалить из {col_name} тема космос"
    )
    send(user_id, msg, keyboard=kb_collections())

def ask_collection_action(user_id, action):
    set_pending(user_id, "await_collection_name", {"action": action}, return_menu="collections")

    prompts = {
        "create": "Напиши название новой подборки.",
        "delete": "Напиши название подборки, которую нужно удалить.",
        "show": "Напиши название подборки, которую нужно показать.",
        "read": "Напиши название подборки, которую нужно читать.",
        "add": "Напиши название подборки, куда добавить источник.",
        "remove": "Напиши название подборки, из которой удалить источник."
    }
    send(user_id, prompts.get(action, "Напиши название подборки."), keyboard=kb_collections())

def select_collection_to_read(user_id):
    with db_lock:
        conn = get_conn()
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM collections WHERE user_id = ? ORDER BY name COLLATE NOCASE", (str(user_id),))
        rows = cursor.fetchall()
        conn.close()

    if not rows:
        send(user_id, "У тебя пока нет подборок. Сначала создай подборку.", keyboard=kb_collections())
        return

    names = [r[0] for r in rows]
    msg = "📂 Выбери подборку для чтения (введи номер):\n\n"
    for i, name in enumerate(names, 1):
        msg += f"{i}. {name}\n"
    set_pending(user_id, "await_select_collection", {"collections": names}, return_menu="collections")
    send(user_id, msg, keyboard=kb_collections())

# =========================
# RESULT LIST MENU
# =========================
def show_main_buttons_after_action(user_id):
    send(user_id, "Готово.", keyboard=kb_result())

# =========================
# COMMAND HANDLERS
# =========================
def handle_main_command(user_id, cmd, original):
    st = get_state(user_id)

    if cmd in ["начать", "привет", "help", "помощь", "❓ помощь"]:
        show_main_menu(user_id, "🤖 Бот готов к работе.\nНажимай кнопки ниже.")
        return True

    if cmd in ["📰 новости", "новости"]:
        show_news_menu(user_id)
        return True

    if cmd in ["📂 подборки", "подборки"]:
        show_collections_menu(user_id)
        return True

    if cmd in ["🕘 история", "история", "моя история"]:
        show_history(user_id)
        return True

    if cmd in ["⚙️ настройки", "настройки"]:
        show_settings_menu(user_id)
        return True

    if cmd in ["❓ помощь", "помощь"]:
        show_help(user_id)
        return True

    if cmd in ["📢 посты сообщества", "посты сообщества"]:
        set_pending(user_id, "await_vk_community", return_menu="main")
        send(user_id, "Введи короткое имя или ссылку на сообщество ВК.\nПример: rbc или https://vk.com/rbc", keyboard=kb_main())
        return True

    if cmd in ["наука", "технологии", "спорт", "экономика"]:
        limit = get_news_count(user_id)
        articles = fetch_news(cmd, count=limit, page=1)
        if not articles:
            send(user_id, "Новости не найдены.", keyboard=kb_news())
            return True

        items = [article_to_item(a, kind="news") for a in articles]
        set_paged_list_context(user_id, "news_query", items, limit, header=f"📰 Тема: {cmd}", meta={"query_type": "topic", "query": cmd})
        add_to_history(user_id, f"Категория: {cmd}", "", "topic")
        render_current_page(user_id, keyboard=kb_result())
        return True

    m = re.match(r"^поиск\s+(.+)$", original, flags=re.I)
    if cmd == "поиск" or m:
        if m:
            query = m.group(1).strip()
            if not query:
                set_pending(user_id, "await_search_query", return_menu="news")
                send(user_id, "Напиши поисковый запрос.", keyboard=kb_news())
                return True
            limit = get_news_count(user_id)
            articles = fetch_news_search(query, count=limit, page=1)
            if not articles:
                send(user_id, "Ничего не найдено.", keyboard=kb_news())
                return True
            items = [article_to_item(a, kind="news") for a in articles]
            set_paged_list_context(user_id, "news_query", items, limit, header=f"🔎 Поиск: {query}", meta={"query_type": "search", "query": query})
            add_to_history(user_id, f"Поиск: {query}", "", "search")
            render_current_page(user_id, keyboard=kb_result())
            return True

        set_pending(user_id, "await_search_query", return_menu="news")
        send(user_id, "Напиши поисковый запрос.", keyboard=kb_news())
        return True

    if cmd in ["читать", "прочитать"]:
        ask_current_item_action(user_id, "read")
        return True

    if cmd == "кратко":
        ask_current_item_action(user_id, "summary")
        return True

    if cmd in ["еще", "ещё"]:
        handle_more(user_id)
        return True

    m = re.match(r"^читать\s+\d+$", cmd)
    if m:
        if not st.get("current_view"):
            send(user_id, "Сначала открой список.", keyboard=kb_main())
            return True
        num = int(re.findall(r"\d+", cmd)[0])
        read_item_by_number(user_id, num)
        return True

    m = re.match(r"^кратко\s+\d+$", cmd)
    if m:
        if not st.get("current_view"):
            send(user_id, "Сначала открой список.", keyboard=kb_main())
            return True
        num = int(re.findall(r"\d+", cmd)[0])
        summarize_item_by_number(user_id, num)
        return True

    m = re.match(r"^новостей\s+(\d+)$", cmd)
    if m:
        count = set_news_count(user_id, int(m.group(1)))
        send(user_id, f"✅ Количество новостей за раз установлено: {count}", keyboard=kb_settings())
        return True

    m = re.match(r"^(\d+)\s+новостей$", cmd)
    if m:
        count = set_news_count(user_id, int(m.group(1)))
        send(user_id, f"✅ Количество новостей за раз установлено: {count}", keyboard=kb_settings())
        return True

    return False

def handle_collections_command(user_id, cmd, original):
    if cmd == "список":
        show_collection_list(user_id)
        return True

    if cmd == "создать":
        ask_collection_action(user_id, "create")
        return True

    if cmd == "показать":
        ask_collection_action(user_id, "show")
        return True

    if cmd == "читать":
        ask_collection_action(user_id, "read")
        return True

    if cmd in ["выбрать и читать", "📖 выбрать и читать"]:
        select_collection_to_read(user_id)
        return True

    if cmd == "добавить источник":
        ask_collection_action(user_id, "add")
        return True

    if cmd == "удалить источник":
        ask_collection_action(user_id, "remove")
        return True

    if cmd == "удалить подборку":
        ask_collection_action(user_id, "delete")
        return True

    if cmd in ["назад"]:
        show_main_menu(user_id)
        return True

    return False

def handle_news_command(user_id, cmd, original):
    if cmd == "назад":
        show_main_menu(user_id)
        return True

    if cmd == "поиск":
        set_pending(user_id, "await_search_query", return_menu="news")
        send(user_id, "Напиши поисковый запрос.", keyboard=kb_news())
        return True

    if cmd in ["наука", "технологии", "спорт", "экономика"]:
        return handle_main_command(user_id, cmd, original)

    return False

def handle_settings_command(user_id, cmd, original):
    if cmd == "назад":
        show_main_menu(user_id)
        return True

    m = re.match(r"^(\d+)\s+новостей$", cmd)
    if m:
        count = set_news_count(user_id, int(m.group(1)))
        show_settings_menu(user_id, f"✅ Сохранено: {count} новостей за раз.")
        return True

    if cmd in ["3 новостей", "5 новостей", "10 новостей"]:
        count = int(cmd.split()[0])
        count = set_news_count(user_id, count)
        show_settings_menu(user_id, f"✅ Сохранено: {count} новостей за раз.")
        return True

    return False

def handle_pending_item_action(user_id, cmd, original):
    st = get_state(user_id)
    if st.get("step") != "await_item_number":
        return False

    if cmd == "назад":
        clear_pending(user_id)
        render_current_page(user_id, keyboard=kb_result())
        return True

    if not re.search(r"\d+", original):
        send(user_id, "Нужен номер из текущего списка.", keyboard=kb_result())
        return True

    try:
        num = int(re.findall(r"\d+", original)[0])
    except Exception:
        send(user_id, "Нужен номер из текущего списка.", keyboard=kb_result())
        return True

    action = st.get("data", {}).get("action")
    clear_pending(user_id)

    if action == "read":
        read_item_by_number(user_id, num)
    else:
        summarize_item_by_number(user_id, num)

    return True

def handle_pending_collections(user_id, original, cmd):
    st = get_state(user_id)
    if not st.get("step"):
        return False

    if st["step"] == "await_search_query":
        query = original.strip()
        if not query:
            send(user_id, "Напиши поисковый запрос.", keyboard=kb_news())
            return True
        clear_pending(user_id)
        show_news_query_page(user_id, "search", query, 1)
        add_to_history(user_id, f"Поиск: {query}", "", "search")
        return True

    if st["step"] == "await_collection_name":
        return process_pending(user_id, original, cmd)

    if st["step"] in ["await_source_type", "await_source_type_remove", "await_source_value", "await_source_value_remove"]:
        return process_pending(user_id, original, cmd)

    if st["step"] == "await_item_number":
        return handle_pending_item_action(user_id, cmd, original)

    if st["step"] == "await_select_collection":
        return process_pending(user_id, original, cmd)

    if st["step"] == "await_vk_community":
        return process_pending(user_id, original, cmd)

    return False

# =========================
# MAIN HANDLE
# =========================
def handle(user_id, text):
    original = text.strip()
    cmd = normalize_cmd(text)
    st = get_state(user_id)

    if st.get("step"):
        if handle_pending_collections(user_id, original, cmd):
            return

    if handle_main_command(user_id, cmd, original):
        return

    if st.get("menu") == "news" and handle_news_command(user_id, cmd, original):
        return

    if st.get("menu") == "collections" and handle_collections_command(user_id, cmd, original):
        return

    if st.get("menu") == "settings" and handle_settings_command(user_id, cmd, original):
        return

    if cmd in ["назад"]:
        show_main_menu(user_id)
        return

    send(user_id, "Не понял команду. Нажми «❓ Помощь».", keyboard=kb_main())

# =========================
# STARTUP
# =========================
if __name__ == "__main__":
    import urllib3
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

    print("✅ Бот успешно запущен!")

    while True:
        try:
            for event in longpoll.listen():
                if event.type == VkBotEventType.MESSAGE_NEW:
                    u_id = event.object.message["from_id"]
                    u_text = event.object.message["text"]
                    threading.Thread(target=handle, args=(u_id, u_text), daemon=True).start()
        except Exception as e:
            print(f"Критическая ошибка LongPoll: {e}")
            time.sleep(5)