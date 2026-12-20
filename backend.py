from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
import asyncio, datetime, random
from io import BytesIO
import cv2
import numpy as np
from PIL import Image

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

BOT_STATE = {"state": "idle", "detail": "", "attempt": 0}

class LoginReq(BaseModel):
    username: str
    password: str

class BotReq(BaseModel):
    link: str
    address: str
    payment: str
    mode: str
    target: str

def _to_cv(pil_img):
    return cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)

def find_slider_offset(puzzle_pil, piece_pil=None):
    bg = _to_cv(puzzle_pil)
    gray = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 60, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    candidates = []
    h, w = gray.shape
    for c in contours:
        x, y, cw, ch = cv2.boundingRect(c)
        aspect = cw / max(ch, 1)
        if 0.08 * w < cw < 0.35 * w and 0.7 < aspect < 1.4:
            candidates.append((cw * ch, x, y, cw, ch))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    _, gx, gy, gw, gh = candidates[0]
    if piece_pil is not None:
        piece = _to_cv(piece_pil)
        pgray = cv2.cvtColor(piece, cv2.COLOR_BGR2GRAY)
        res = cv2.matchTemplate(gray, pgray, cv2.TM_CCOEFF_NORMED)
        _, _, _, max_loc = cv2.minMaxLoc(res)
        return float(max_loc[0] - gx)
    return float(gx)

def find_click_point(puzzle_pil):
    img = _to_cv(puzzle_pil)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 80, 180)
    blur = cv2.GaussianBlur(edges, (9, 9), 0)
    _, thresh = cv2.threshold(blur, 20, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    best, best_score = None, 0
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w < 15 or h < 15:
            continue
        score = cv2.countNonZero(edges[y:y+h, x:x+w])
        if score > best_score:
            best_score = score
            best = (x + w // 2, y + h // 2)
    return best

def solve_local(puzzle_pil, piece_pil=None):
    off = find_slider_offset(puzzle_pil, piece_pil)
    if off is not None:
        return {"type": "slider", "offset": off}
    pt = find_click_point(puzzle_pil)
    if pt is not None:
        return {"type": "click", "point": pt}
    return None

FINGERPRINT = """
Object.defineProperty(navigator,'webdriver',{get:()=>undefined});
Object.defineProperty(navigator,'languages',{get:()=>['id-ID','id','en-US','en']});
Object.defineProperty(navigator,'plugins',{get:()=>[1,2,3,4,5]});
window.chrome={runtime:{}};
"""

async def detect_puzzle(page):
    for s in ["div[class*='captcha']", "div[class*='slider']", "iframe[src*='captcha']", "img[src*='captcha']"]:
        loc = page.locator(s)
        if await loc.count() > 0 and await loc.first.is_visible():
            return s
    if await page.locator("text=/geser|verifikasi|verify/i").count() > 0:
        return "text:puzzle"
    return None

async def solve_with_vision(page, sel):
    try:
        el = page.locator(sel).first
        img_bytes = await el.screenshot()
        puzzle_pil = Image.open(BytesIO(img_bytes))

        piece_pil = None
        piece_loc = page.locator("img[class*='piece'], div[class*='piece']")
        if await piece_loc.count() > 0:
            try:
                piece_pil = Image.open(BytesIO(await piece_loc.first.screenshot()))
            except Exception:
                pass

        result = solve_local(puzzle_pil, piece_pil)
        if not result:
            return False

        box = await el.bounding_box()
        if not box:
            return False

        if result["type"] == "slider":
            offset = abs(result["offset"])
            sx = box["x"] + 20
            sy = box["y"] + box["height"] / 2
            await page.mouse.move(sx, sy)
            await page.mouse.down()
            steps = random.randint(25, 40)
            for i in range(1, steps + 1):
                t = i / steps
                await page.mouse.move(sx + offset * t, sy + random.uniform(-1.5, 1.5))
                await asyncio.sleep(random.uniform(0.008, 0.02))
            await page.mouse.up()
            await asyncio.sleep(1.2)
            return True

        elif result["type"] == "click":
            x, y = result["point"]
            abs_x = box["x"] + x * (box["width"] / puzzle_pil.width)
            abs_y = box["y"] + y * (box["height"] / puzzle_pil.height)
            await page.mouse.move(abs_x, abs_y)
            await asyncio.sleep(random.uniform(0.08, 0.2))
            await page.mouse.click(abs_x, abs_y)
            await asyncio.sleep(1.2)
            return True

        return False
    except Exception as e:
        BOT_STATE["detail"] = f"vision error: {e}"
        return False

async def run_bot(req: BotReq):
    from playwright.async_api import async_playwright
    try:
        target = datetime.datetime.fromisoformat(req.target.replace("Z", "+00:00")).astimezone().replace(tzinfo=None)
        open_at = target - datetime.timedelta(seconds=3)
        BOT_STATE.update(state="waiting", detail=f"nunggu {target}", attempt=0)

        while True:
            d = (open_at - datetime.datetime.now()).total_seconds()
            if d <= 0:
                break
            await asyncio.sleep(min(d - 1, 5) if d > 2 else 0.01)

        async with async_playwright() as p:
            browser = await p.chromium.launch(
                headless=True,
                args=["--no-sandbox", "--disable-blink-features=AutomationControlled"]
            )
            ctx = await browser.new_context(locale="id-ID", viewport={"width": 1366, "height": 768})
            page = await ctx.new_page()
            await page.add_init_script(FINGERPRINT)
            await page.goto(req.link, wait_until="domcontentloaded")

            BOT_STATE.update(state="buying")
            for i in range(500):
                BOT_STATE["attempt"] = i + 1

                sel = await detect_puzzle(page)
                if sel:
                    ok = await solve_with_vision(page, sel)
                    if not ok:
                        await asyncio.sleep(2)
                    continue

                btn = page.locator("button:has-text('Beli Sekarang'),button:has-text('Buy Now')")
                if await btn.count() > 0:
                    try:
                        await btn.first.click(timeout=600)
                        await page.wait_for_load_state("domcontentloaded", timeout=3500)

                        if req.address:
                            kw = req.address.split(",")[0].strip()
                            loc = page.locator(f"text={kw}")
                            if await loc.count() > 0:
                                try:
                                    await loc.first.click(timeout=400)
                                except Exception:
                                    pass

                        if req.payment:
                            loc = page.locator(f"text={req.payment}")
                            if await loc.count() > 0:
                                try:
                                    await loc.first.click(timeout=400)
                                except Exception:
                                    pass

                        for s in ["button:has-text('Buat Pesanan')", "button:has-text('Pesan')", "button:has-text('Place Order')"]:
                            loc = page.locator(s)
                            if await loc.count() > 0:
                                await loc.first.click(timeout=800)
                                break
                        break
                    except Exception:
                        pass

                await asyncio.sleep(0.08)

            await asyncio.sleep(3)
            await browser.close()

        BOT_STATE.update(state="done", detail="selesai")
    except Exception as e:
        BOT_STATE.update(state="failed", detail=str(e))

@app.get("/")
async def root():
    return FileResponse("index.html")

@app.post("/login")
async def login(req: LoginReq):
    if not req.username or not req.password:
        return {"loggedIn": False, "detail": "kredensial kosong"}
    return {"loggedIn": True, "username": req.username}

@app.post("/start")
async def start(req: BotReq):
    asyncio.create_task(run_bot(req))
    return {"status": "started", "target": req.target, "mode": req.mode, "interval_ms": 80}

@app.get("/status")
async def status():
    return BOT_STATE
