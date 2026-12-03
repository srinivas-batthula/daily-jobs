# Daily Dev Job Radar (`daily-jobs`)

An automated job discovery and filtering pipeline that scrapes listings across LinkedIn, public Telegram channels, direct company ATS boards (Greenhouse, Lever, Ashby), and startup job sources, filters out scams/spam and ranks relevance using Gemini structured JSON output, and delivers a daily HTML email digest via Brevo—paired with a static subscriber signup page in `docs/` for GitHub Pages.

![./assets/arch.png](./assets/arch.png)

---

## Local Setup & Running Locally

### 1. Clone and Create a Virtual Environment
```bash
git clone <your-repo-url> daily-jobs
cd daily-jobs

python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux / Git Bash:
source .venv/bin/activate

pip install -e .
pip install pytest python-dotenv
```

### 2. Configure Environment Variables (`.env`)
Copy `.env.example` to `.env` and fill in your values (do not commit `.env` to Git):

```env
# Required: Gemini API for anti-fake detection and relevance scoring
GEMINI_API_KEY=your_gemini_api_key

# Required for email delivery via Brevo (no custom domain required)
BREVO_API_KEY=your_brevo_api_key
SENDER_EMAIL=your_verified_sender@gmail.com

# Choose ONE subscriber source:
# Option A: Brevo Contacts List numeric ID
BREVO_LIST_ID=
# Option B: Published Google Sheet CSV URL (from a linked Google Form)
SUBSCRIBERS_CSV_URL=

# Optional: For Wellfound / YC Work at a Startup / HiringCafe actors
APIFY_TOKEN=
```

### 3. Customize `config.yaml` for Your Profile
Edit `config.yaml` to set:
* **Target roles & keywords** (e.g., `Backend Engineer`, `Full Stack Engineer`, `AI Engineer`, `Software Engineer`)
* **Locations** (e.g., `Hyderabad`, `Remote`, `Bengaluru`)
* **Public Telegram channel usernames** (e.g., `t.me/s/<channel_name>`)
* **Company ATS boards** (`greenhouse`, `lever`, `ashby` slugs)
* **Minimum match score** (`min_match_score`, e.g., `70`)

### 4. Run Tests, Preview Signup Site, and Execute `main.py`
```bash
# 1. Run unit & mocked tests
pytest -v

# 2. Preview the GitHub Pages signup page locally (http://localhost:8000)
python -m http.server 8000 --directory docs

# 3. Run the end-to-end job radar pipeline
python main.py
```

> **Deduplication check:** `seen_jobs.json` records processed job hashes so re-running `python main.py` immediately skips already-seen listings and avoids duplicate emails. Reset `seen_jobs.json` to `{}` if you want to re-test on the same listings.

---

## Custom Running for your UseCase (Self-Hosting or Subscribing)

There are two ways other developers can use this with their own preferences:

### Option A: Subscribe to Your Hosted Radar (Zero Setup for Users)
1. Enable **GitHub Pages** on your repository (**Settings → Pages → Source: Deploy from a branch → `main` / `/docs`**).
2. Connect the signup form in `docs/index.html` to your **Brevo Contact List** (`BREVO_LIST_ID`) or **Google Form / Google Sheet** (`SUBSCRIBERS_CSV_URL`).
3. New subscribers added to that list/sheet automatically receive the daily digest whenever your scheduled GitHub Action runs (or when triggered via `workflow_dispatch`).

### Option B: Fork & Run Custom Filters for Another User
Each user who wants custom roles, locations, Telegram channels, ATS boards, or email delivery can run their own isolated instance:

1. **Fork the repository** on GitHub.
2. **Customize `config.yaml`:** Update roles, locations, Telegram channels, company ATS slugs, and `min_match_score` to match the user's target profile.
3. **Reset `seen_jobs.json` to `{}`** in the fork so their first run captures fresh listings for their own filters.
4. **Configure Repository Secrets** (**Settings → Secrets and variables → Actions**):
   * `GEMINI_API_KEY`
   * `BREVO_API_KEY`
   * `SENDER_EMAIL` (verified in that user's Brevo account)
   * `BREVO_LIST_ID` or `SUBSCRIBERS_CSV_URL` (pointing to that user's subscriber list/sheet)
   * `APIFY_TOKEN` (optional)
5. **Enable GitHub Actions** and run `.github/workflows/radar.yml` on its daily cron schedule or manually via **Actions → Run workflow**.
