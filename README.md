# 🤖 ErrorFix Pro: RAG + LLM + LangChain

Paste a Python error → the app finds the most similar errors in a **200-error knowledge base** (retrieval), then a **Gemini LLM** writes a friendly answer with the error name, cause, step-by-step fix and a code example.

**Stack:** Python · Streamlit · LangChain · Gemini (LLM) · Hugging Face (free local embeddings) · Git/GitHub · Jenkins (CI) · Streamlit Cloud (deploy)
This project is 100% **Python**. The `Jenkinsfile` is the only non-Python file (Groovy syntax, used by Jenkins).

## Folder structure
```
errorfix-pro/
├── app.py                         # the single-page app (data + RAG + UI)
├── requirements.txt               # libraries
├── Jenkinsfile                    # CI pipeline
├── tests/
│   ├── test_knowledge_base.py     # checks Jenkins runs (no API key needed)
│   └── test_security.py           # makes sure no API key is typed in the code
├── .streamlit/
│   └── secrets.toml.example       # where the API key goes
├── .gitignore
└── README.md
```

## How RAG works here (simple words)
1. **Knowledge base:** 200 error notes in the `docs` list.
2. **Embeddings:** each note becomes a list of numbers that represents its meaning. This is done **on your own machine** by a free Hugging Face model (`all-MiniLM-L6-v2`), so there is no Gemini embedding quota and no `429` error. Only the final answer uses the Gemini API key.
3. **Vector store:** keeps all those numbers so we can search by meaning.
4. **Retrieve:** the user's error is embedded too; the top-k closest notes are found.
5. **Generate:** the notes + the user's error go into a prompt; the LLM writes the answer.

```
User error → embed → vector search (top-k) → prompt (context + error) → Gemini → answer
```
LangChain glue: `PromptTemplate | ChatGoogleGenerativeAI | StrOutputParser` (called an LCEL chain).

## Step 1: Get a free Gemini API key
Go to https://aistudio.google.com/app/apikey → sign in → **Create API key** → copy it.

## Step 2: Run on your computer
```bash
cd errorfix-pro
python -m venv .venv
.venv\Scripts\activate           # Windows
# source .venv/bin/activate      # Mac / Linux
pip install -r requirements.txt
streamlit run app.py
```
Paste your key in the sidebar and test with `KeyError: 'age'`.
Optional: copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and put your key there so you don't paste it every time.

Run the same tests Jenkins runs:
```bash
pip install pytest
dir tests
pytest -q
```

## Step 3: Push to GitHub
1. github.com → **New repository** → name `errorfix-pro`, **Public**, no README → **Create**.
2. In your project folder:
```bash
git init
git add .
git commit -m "ErrorFix Pro: RAG + LLM + LangChain"
git branch -M main
git remote add origin https://github.com/<your-username>/errorfix-pro.git
git push -u origin main
```
3. Check that `.streamlit/secrets.toml` is **not** on GitHub (it is in `.gitignore`).

## Step 4: Deploy on Streamlit Community Cloud (free)
1. share.streamlit.io → **Continue with GitHub**.
2. **Create app** → repository `<your-username>/errorfix-pro`, branch `main`, main file `app.py`.
3. **Advanced settings → Secrets**, paste:
   ```
   GOOGLE_API_KEY = "your-gemini-api-key"
   ```
4. Click **Deploy** (2-3 minutes). Share the link on your resume and LinkedIn.

Every `git push` to `main` redeploys the app automatically.

**Cost safety:** a key in Secrets is used by everyone who opens your link. Keep it on a free-tier key, or leave Secrets empty so each visitor pastes their own key in the sidebar.

## Step 5: Add Jenkins (CI)
**What Jenkins does here:** on every change it runs the pipeline in `Jenkinsfile`: **Checkout → Setup → Syntax check → Test → Deploy message**. If something breaks, the build turns red *before* you notice a broken app. Streamlit Cloud does the actual deploy; Jenkins is the quality gate.

```
You git push → GitHub → Jenkins (syntax check + tests) ┐
                      └→ Streamlit Cloud (auto redeploy) ┘
```

### 5.1 Install Jenkins on your computer
- **Easiest (Docker):** `docker run -p 8080:8080 -p 50000:50000 jenkins/jenkins:lts-jdk17`
  Note: the plain Jenkins image has no Python. Use the Windows/Linux installer if you do not want to add Python to Docker.
- **Windows installer:** download the LTS `.msi` from jenkins.io → install → open http://localhost:8080 → unlock with the password shown in the file path on screen → **Install suggested plugins** → create admin user.
- **Python must be installed on the Jenkins machine** (`python --version` works for all users; on Windows tick "Add Python to PATH" at install).

### 5.2 Create the job
1. Jenkins home → **New Item** → name `errorfix-pro` → **Pipeline** → OK.
2. Under **Pipeline**: Definition = **Pipeline script from SCM**.
3. SCM = **Git**, Repository URL = `https://github.com/<your-username>/errorfix-pro.git`, Branch = `*/main`.
4. Script Path = `Jenkinsfile` → **Save**.
5. Click **Build Now**. Open the build → **Console Output**. Green ✔ = all stages passed.

### 5.3 Run it automatically
- **Simple (works on localhost):** job → Configure → Build Triggers → tick **Poll SCM** → schedule `H/5 * * * *` (checks GitHub every 5 minutes).
- **Instant (needs a public Jenkins URL):** GitHub repo → Settings → Webhooks → Payload URL `http://<jenkins-url>/github-webhook/`, and tick **GitHub hook trigger** in the job.

### 5.4 Prove it works (good interview demo)
1. In `tests/test_knowledge_base.py`, change `>= 100` to `>= 500` and push. The build fails (red).
2. Change it back and push. The build passes (green).

## Common problems
| Problem | Fix |
|---|---|
| `404 model not found` or similar | A Gemini model name was retired. Change `LLM_MODEL` at the top of `app.py` (or set the `GEMINI_MODEL` environment variable) (see https://ai.google.dev/gemini-api/docs/models) |
| First start is slow | The first run downloads the small embedding model (about 90 MB) and builds the index. Later runs are fast |
| Streamlit Cloud first deploy is slow | `sentence-transformers` brings PyTorch, so the install can take several minutes. Wait for it to finish |
| `No module named 'sentence_transformers'` | Make sure `sentence-transformers` and `langchain-huggingface` are in `requirements.txt` |
| `429` / quota or rate limit | Wait a minute, or use another key |
| `API key not valid` | Re-copy the key from AI Studio, no spaces |
| Streamlit Cloud `ModuleNotFoundError` | Add the package to `requirements.txt` and push |
| Jenkins: `python not found` | Install Python on the Jenkins machine and add it to PATH; restart Jenkins |
| Jenkins: `git` authentication error | Repo must be Public, or add GitHub credentials in the job |
| `git push` rejected | `git pull --rebase origin main` then push |

## Interview answers
- **What is it?** A RAG chatbot using LangChain and Gemini. It retrieves similar errors from a 200-item knowledge base and the LLM explains the fix.
- **Why RAG?** The LLM gets verified knowledge as context, so answers are more accurate and consistent, and I can update the knowledge base without retraining.
- **What are embeddings?** Numbers that represent meaning, so similar errors sit close together and can be found by similarity search.
- **Why LangChain?** It connects the parts (prompt, LLM, output parser) as one chain and swaps models easily.
- **Why local Hugging Face embeddings?** They are free, work offline after the first download, and avoid API quota limits. The trade-off is a heavier install (PyTorch) and a slower first start.
- **Why FAISS?** It is a fast, widely used library for similarity search over embeddings. With 200 documents it runs in memory in milliseconds. For production-scale data I would move to a managed vector database such as Chroma or Pinecone.
- **What does Jenkins do?** CI: on every push it checks the syntax and runs tests so a broken change is caught early. Streamlit Cloud then redeploys from GitHub.
- **Limitations?** The index is rebuilt on each server restart, it depends on an external API (rate limits), and it only knows Python errors.
- **Next steps:** add more errors from real projects, save the vector store to disk, add user feedback (👍/👎), build a Docker image in Jenkins.