# ErrorFix Pro - 200 Python errors - RAG + LLM + LangChain (single-file Streamlit app)
# Run:  pip install -r requirements.txt
#       streamlit run app.py
import os

import streamlit as st
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings

# Gemini model names change over time. Override with an environment variable if Google retires one.
LLM_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")
# Embeddings run FREE on your own machine (no Google quota, no 429 errors). Downloaded once (~90 MB).
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# ---------- KNOWLEDGE BASE: ERRORS (each line = error + fix) ----------
docs = [
# 1-20 Main Python
"SyntaxError: invalid syntax. Fix: Check missing ':' and brackets.",
"NameError: name 'x' is not defined. Fix: Define variable before use.",
"TypeError: can only concatenate str not int. Fix: Use str(20).",
"ValueError: invalid literal for int(). Fix: Don't do int('abc').",
"IndentationError: expected an indented block. Fix: Use 4 spaces.",
"ModuleNotFoundError: No module named 'pandas'. Fix: pip install pandas",
"ZeroDivisionError: division by zero. Fix: Check if x != 0.",
"IndexError: list index out of range. Fix: Index starts from 0.",
"KeyError: KeyError 'name'. Fix: Use dict.get('name').",
"AttributeError: 'list' has no attribute 'add'. Fix: Use append().",
"FileNotFoundError: No such file. Fix: Check file name and path.",
"ImportError: cannot import name. Fix: Check spelling, pip install.",
"PermissionError: Permission denied. Fix: Close file, run as admin.",
"MemoryError: out of memory. Fix: Use smaller data, batch process.",
"RecursionError: maximum recursion depth exceeded. Fix: Add base condition.",
"ArithmeticError: math error. Fix: Check numbers, division, overflow.",
"AssertionError: assert failed. Fix: Check assert condition is True.",
"EOFError: EOF when reading a line. Fix: Check input() is given.",
"FloatingPointError: float operation failed. Fix: Check float values.",
"GeneratorExit: generator closed early. Fix: Handle close properly.",
# 21-40 Built-in
"KeyboardInterrupt: program stopped by Ctrl+C. Fix: Use try-except.",
"LookupError: base class for Index and Key. Fix: Check index/key exists.",
"NotImplementedError: method not implemented. Fix: Implement method.",
"OSError: operating system error. Fix: Check file, path, permission.",
"OverflowError: number too large. Fix: Use smaller number, use float.",
"ReferenceError: weak reference dead. Fix: Check object still exists.",
"RuntimeError: generic runtime error. Fix: Check logic, loop.",
"StopIteration: no more items in iterator. Fix: Use for loop or check next().",
"SystemError: internal system error. Fix: Restart, check Python version.",
"TabError: inconsistent use of tabs. Fix: Use only spaces, not tabs.",
"TimeoutError: operation timed out. Fix: Increase timeout, check internet.",
"UnicodeDecodeError: can't decode bytes. Fix: Use encoding='utf-8'.",
"UnicodeEncodeError: can't encode character. Fix: Use .encode('utf-8', 'ignore').",
"UnicodeError: unicode related error. Fix: Check encoding.",
"UnboundLocalError: local variable referenced before assignment. Fix: Define variable first or use global.",
"FileExistsError: file already exists. Fix: Check if exists before creating.",
"IsADirectoryError: Is a directory. Fix: Give file path, not folder path.",
"NotADirectoryError: Not a directory. Fix: Path is file, not folder.",
"InterruptedError: operation interrupted. Fix: Retry operation.",
"ConnectionError: connection failed. Fix: Check internet.",
# 41-60 Connection + Warnings
"ConnectionRefusedError: connection refused. Fix: Check server is running, port correct.",
"ConnectionResetError: connection reset by peer. Fix: Retry, check server.",
"ConnectionAbortedError: connection aborted. Fix: Retry request.",
"BrokenPipeError: broken pipe. Fix: Check receiver still open.",
"ChildProcessError: child process failed. Fix: Check subprocess command.",
"ProcessLookupError: process not found. Fix: Check PID exists.",
"BlockingIOError: operation would block. Fix: Use non-blocking or wait.",
"BufferError: buffer error. Fix: Check buffer size.",
"DeprecationWarning: feature is old. Fix: Use new function as suggested.",
"FutureWarning: feature will change. Fix: Update code as suggested.",
"TypeError: 'int' object is not iterable. Fix: Use list or range.",
"TypeError: 'NoneType' object is not subscriptable. Fix: Function returned None, check return.",
"TypeError: 'NoneType' object is not callable. Fix: Variable is None, not function.",
"TypeError: list indices must be integers. Fix: Use int index, not string.",
"TypeError: unsupported operand for +: 'int' and 'str'. Fix: Convert both to same type.",
"TypeError: missing required positional argument. Fix: Pass all required arguments.",
"TypeError: takes 1 positional argument but 2 given. Fix: Check function definition.",
"TypeError: 'str' object is not callable. Fix: You used variable name same as function, like str = 'hi'.",
"TypeError: object of type 'int' has no len(). Fix: len() only for list, string, dict.",
"TypeError: argument of type 'int' is not iterable. Fix: Use 'in' only on list, dict, string.",
# 61-80 ValueError / Index / Attribute
"ValueError: too many values to unpack. Fix: Number of variables must match values.",
"ValueError: not enough values to unpack. Fix: Check list length.",
"ValueError: substring not found. Fix: Check string contains substring before index().",
"ValueError: could not convert string to float. Fix: Check string is number.",
"ValueError: max() arg is an empty sequence. Fix: Check list not empty.",
"ValueError: invalid date. Fix: Check day/month correct.",
"ValueError: dictionary update sequence. Fix: Use dict() correctly.",
"ValueError: I/O operation on closed file. Fix: Open file before read/write.",
"IndexError: string index out of range. Fix: Check len(string).",
"IndexError: tuple index out of range. Fix: Tuple index starts 0.",
"IndexError: pop from empty list. Fix: Check if list not empty before pop().",
"KeyError: 0, 1, 2 in dict. Fix: Check dict keys with list(dict.keys()).",
"AttributeError: 'NoneType' has no attribute. Fix: Variable is None, check function return.",
"AttributeError: 'dict' has no attribute 'append'. Fix: Dict uses dict[key]=value, not append.",
"AttributeError: 'str' has no attribute 'append'. Fix: String is immutable, use + .",
"AttributeError: module has no attribute. Fix: Check module name, reinstall.",
"AttributeError: 'int' object has no attribute 'split'. Fix: Convert to str first.",
"NameError: name 'True' is misspelled as 'true'. Fix: Python uses True, False capital.",
"NameError: name 'pd' is not defined. Fix: Add import pandas as pd at top.",
"NameError: name 'np' is not defined. Fix: Add import numpy as np at top.",
# 81-100 Pandas / Numpy / JSON / HTTP
"Pandas KeyError: column not found. Fix: Check df.columns, spelling.",
"Pandas ValueError: cannot reindex. Fix: Check index values.",
"Pandas TypeError: cannot convert. Fix: Use pd.to_numeric(errors='coerce').",
"Pandas ParserError: Error tokenizing data. Fix: Check CSV delimiter, use sep=','.",
"Pandas EmptyDataError: No columns to parse. Fix: CSV is empty.",
"Numpy ValueError: shapes not aligned. Fix: Check matrix shapes.",
"Numpy IndexError: too many indices. Fix: Check array dimensions.",
"Numpy TypeError: ufunc did not contain loop. Fix: Convert dtype.",
"JSONDecodeError: Expecting value line 1. Fix: File is not valid JSON, check file.",
"JSONDecodeError: Extra data. Fix: File has 2 JSON objects, use jsonlines.",
"Pickle UnpicklingError: invalid load key. Fix: File corrupted, check mode 'rb'.",
"sqlite3 OperationalError: no such table. Fix: Check table name, create table first.",
"sqlite3 IntegrityError: UNIQUE constraint failed. Fix: Duplicate value, use different value.",
"HTTPError 404: Not Found. Fix: URL wrong, check link.",
"HTTPError 500: Internal Server Error. Fix: Server problem, retry later.",
"ConnectionError: Max retries exceeded. Fix: Check internet, URL.",
"SSLError: SSL certificate verify failed. Fix: Check date, use verify=False for test only.",
"TimeoutError: Read timed out. Fix: Increase timeout=30.",
"PermissionError: [WinError 32] file is being used. Fix: Close Excel/file first.",
"FileNotFoundError: [Errno 2] No such file. Fix: Keep file in same folder as app.py.",
# 101-120 Syntax / Indent / Name
"SyntaxError: EOL while scanning string literal. Fix: Missing closing quote \".",
"SyntaxError: unexpected EOF while parsing. Fix: Missing closing bracket.",
"SyntaxError: can't assign to literal. Fix: You wrote 5 = x, should be x = 5.",
"SyntaxError: invalid decimal literal. Fix: Variable cannot start with number.",
"IndentationError: unexpected indent. Fix: Remove extra spaces.",
"IndentationError: unindent does not match. Fix: Make all indent same 4 spaces.",
"NameError: name 'os' is not defined. Fix: Add import os at top.",
"NameError: name 'sys' is not defined. Fix: Add import sys at top.",
"NameError: name 'random' is not defined. Fix: Add import random.",
"NameError: name 'math' is not defined. Fix: Add import math.",
"NameError: name 'datetime' is not defined. Fix: Add from datetime import datetime.",
"NameError: name 'json' is not defined. Fix: Add import json.",
"ModuleNotFoundError: No module named 'sklearn'. Fix: pip install scikit-learn",
"ModuleNotFoundError: No module named 'cv2'. Fix: pip install opencv-python",
"ModuleNotFoundError: No module named 'streamlit'. Fix: pip install streamlit",
"ModuleNotFoundError: No module named 'langchain'. Fix: pip install langchain",
"ModuleNotFoundError: No module named 'flask'. Fix: pip install flask",
"ImportError: attempted relative import. Fix: Run with python -m, check package.",
"ImportError: DLL load failed. Fix: Reinstall library, check Python version.",
"TypeError: 'module' object is not callable. Fix: You imported module, not function.",
# 121-140 Type / Value Variations
"ValueError: could not broadcast input array. Fix: Check array shapes in numpy.",
"ZeroDivisionError: float division by zero. Fix: Check denominator.",
"RuntimeError: dictionary changed size during iteration. Fix: Use list(dict.keys()) to loop.",
"ValueError: invalid literal for int() with base 10: '12.5'. Fix: Use float('12.5') then int().",
"TypeError: 'float' object cannot be interpreted as integer. Fix: Use int(float_value).",
"TypeError: string indices must be integers. Fix: Use int index for string, not 'a'.",
"TypeError: 'set' object is not subscriptable. Fix: Set has no index, convert to list.",
"TypeError: 'dict' object is not callable. Fix: You used dict() as variable name.",
"TypeError: unhashable type: 'list'. Fix: List cannot be dict key, use tuple.",
"TypeError: unhashable type: 'dict'. Fix: Dict cannot be dict key.",
"TypeError: can't multiply sequence by non-int. Fix: Use int to multiply list/string.",
"TypeError: sequence item 0: expected str, int found. Fix: Convert all to str before join().",
"TypeError: join() argument must be str. Fix: Use map(str, list) before join.",
"ValueError: list.remove(x): x not in list. Fix: Check 'if x in list' before remove.",
"ValueError: tuple.index(x): x not in tuple. Fix: Check x in tuple first.",
"ValueError: invalid mode: 'rw'. Fix: Mode is 'r', 'w', 'a', 'rb', 'wb'.",
"ValueError: I/O operation on closed file. Fix: Don't close before read.",
"AttributeError: 'tuple' object has no attribute 'append'. Fix: Tuple is immutable, use list.",
"AttributeError: 'set' object has no attribute 'append'. Fix: Set uses add(), not append.",
"AttributeError: 'dict' object has no attribute 'add'. Fix: Dict uses dict[key]=value.",
# 141-160 Attribute / Syntax
"AttributeError: 'int' object has no attribute 'append'. Fix: Int has no append.",
"AttributeError: 'DataFrame' object has no attribute 'append' in new pandas. Fix: Use pd.concat().",
"NameError: free variable referenced before assignment. Fix: Define variable in outer scope.",
"SyntaxError: f-string: unmatched '('. Fix: Close bracket in f-string.",
"SyntaxError: f-string: expecting '}'. Fix: Close } in f-string.",
"SyntaxError: invalid syntax in lambda. Fix: Lambda can have only one expression.",
"SyntaxError: keyword can't be an expression. Fix: You wrote def func(a=1, b) - default must be last.",
"SyntaxError: positional argument follows keyword argument. Fix: Put positional first.",
"SyntaxError: duplicate argument in function. Fix: Two args with same name.",
"SyntaxError: break outside loop. Fix: break only inside for/while.",
"SyntaxError: continue outside loop. Fix: continue only inside loop.",
"SyntaxError: return outside function. Fix: return only inside def.",
"IndentationError: expected an indented block after 'for'. Fix: Add 4 spaces next line.",
"IndentationError: expected an indented block after 'while'. Fix: Add code inside loop.",
"IndentationError: expected an indented block after 'def'. Fix: Add code inside function.",
"IndentationError: expected an indented block after 'class'. Fix: Add code inside class.",
"IndentationError: expected an indented block after 'try'. Fix: Add code inside try.",
"IndentationError: expected an indented block after 'except'. Fix: Add code inside except.",
"FileNotFoundError: No such file 'data.csv'. Fix: Check file in same folder.",
"FileNotFoundError: No such file 'model.pkl'. Fix: Train and save model first.",
# 161-180 File / OS / Library
"FileNotFoundError: No such file 'image.jpg'. Fix: Check image path.",
"PermissionError: [Errno 13] Permission denied on folder. Fix: Run VS Code as admin.",
"OSError: [Errno 22] Invalid argument. Fix: File name has illegal characters like : ? *.",
"OSError: [Errno 28] No space left. Fix: Disk full, delete files.",
"OSError: [Errno 36] File name too long. Fix: Shorten file name.",
"IsADirectoryError: [Errno 21] Is a directory: 'data'. Fix: Give file path, not folder.",
"NotADirectoryError: [Errno 20] Not a directory: 'file.txt/data'. Fix: Path wrong.",
"FileExistsError: [Errno 17] File exists. Fix: Use exist_ok=True or check exists.",
"ModuleNotFoundError: No module named 'torch'. Fix: pip install torch",
"ModuleNotFoundError: No module named 'tensorflow'. Fix: pip install tensorflow",
"ModuleNotFoundError: No module named 'matplotlib'. Fix: pip install matplotlib",
"ModuleNotFoundError: No module named 'requests'. Fix: pip install requests",
"ModuleNotFoundError: No module named 'numpy'. Fix: pip install numpy",
"ModuleNotFoundError: No module named 'PIL'. Fix: pip install Pillow",
"ImportError: cannot import name 'FAISS' from langchain. Fix: pip install langchain-community",
"ImportError: cannot import name 'ChatOpenAI'. Fix: pip install langchain-openai",
"ImportError: attempted relative import with no known parent. Fix: Run as module: python -m folder.file",
"Pandas KeyError: 'Age' not in index. Fix: Check df.columns, column name case-sensitive.",
"Pandas AttributeError: Can only use .str accessor with string values. Fix: Convert to str first.",
"Pandas SettingWithCopyWarning: A value is trying to be set. Fix: Use df.loc[row, col] = value.",
# 181-200 Advanced
"Pandas ValueError: Length of values does not match. Fix: Check list length = rows.",
"Pandas MergeError: No common columns. Fix: Check on= column exists in both.",
"Numpy ValueError: operands could not be broadcast. Fix: Make arrays same shape.",
"Numpy ValueError: setting an array element with sequence. Fix: Use np.array with same length.",
"Numpy LinAlgError: Singular matrix. Fix: Matrix cannot be inverted, check data.",
"JSONDecodeError: Expecting property name enclosed in double quotes. Fix: JSON uses double quotes, not single.",
"JSONDecodeError: Unterminated string. Fix: Missing closing quote in JSON.",
"UnicodeDecodeError: 'utf-8' codec can't decode byte. Fix: Use encoding='latin1' or errors='ignore'.",
"UnicodeEncodeError: 'charmap' codec can't encode character. Fix: Use encoding='utf-8'.",
"ValueError: time data does not match format. Fix: Check date format %Y-%m-%d.",
"ValueError: year is out of range. Fix: Year must be 1 to 9999.",
"ZeroDivisionError: division by zero in pandas. Fix: Use df['a'] / df['b'].replace(0, 1).",
"ZeroDivisionError: modulo by zero. Fix: Check % 0 is not allowed.",
"RuntimeError: Event loop is closed. Fix: Use asyncio.run() correctly.",
"RuntimeError: Working outside of application context in Flask. Fix: Use app.app_context().",
"ValueError: Too many requests, Rate Limit Exceeded for Gemini. Fix: Wait 1 min, use new key.",
"APIError: Invalid API Key for Gemini. Fix: Get new key from aistudio.google.com.",
"TypeError: ChatMessage got unexpected role. Fix: Role must be user, bot, system.",
"AttributeError: 'FAISS' has no attribute 'search'. Fix: Use similarity_search(), not search().",
"ValueError: FAISS vector store is empty. Fix: Add docs before creating DB.",
]

# ---------- UI ----------
st.set_page_config(page_title="ErrorFix Pro", page_icon="🤖")
st.title("🤖 ErrorFix Pro")
st.caption(f"RAG + LLM + LangChain + FAISS + HuggingFace + Gemini | Total Errors: {len(docs)}")


def secret_key() -> str:
    try:
        return st.secrets["GOOGLE_API_KEY"]
    except Exception:
        return os.getenv("GOOGLE_API_KEY", "")


api_key = st.sidebar.text_input("Gemini API Key", type="password") or secret_key()
st.sidebar.markdown("[Get Free Key](https://aistudio.google.com/app/apikey)")
st.sidebar.success(f"Knowledge Base: {len(docs)} Errors Loaded")

if not api_key:
    st.warning("👈 Enter your Gemini API key in the sidebar")
    st.stop()


# ---------- RAG: INDEX (embeddings + FAISS), built once ----------
@st.cache_resource(show_spinner="Building knowledge base (first run downloads a small model)...")
def get_db():
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)  # text -> numbers, runs locally
    return FAISS.from_texts(docs, embeddings)


try:
    db = get_db()
except Exception as exc:
    st.error(f"Could not build the knowledge base. Is `sentence-transformers` installed and the internet on?\n\n{exc}")
    st.stop()

# ---------- RAG: RETRIEVE -> PROMPT -> LLM (LangChain) ----------
retriever = db.as_retriever(search_kwargs={"k": 3})
llm = ChatGoogleGenerativeAI(model=LLM_MODEL, google_api_key=api_key, temperature=0.2)
prompt = PromptTemplate.from_template(
    "You are a friendly Python teacher. Use the context to help. "
    "If the context does not match the error, say so and answer from your own knowledge.\n"
    "Context:\n{context}\n\nUser Error: {question}\n"
    "Give answer as:\n1. Error Name:\n2. Why it happened: (1 line)\n"
    "3. Fix: (Step by step)\n4. Correct Code Example:"
)
answer_chain = prompt | llm | StrOutputParser()  # LangChain pipe: prompt -> LLM -> plain text


def format_docs(found) -> str:
    return "\n".join(f"- {d.page_content}" for d in found)


# ---------- CHAT ----------
if "msgs" not in st.session_state:
    st.session_state.msgs = [{"role": "assistant",
                              "content": f"Hi! I am ErrorFix Pro. I know {len(docs)} errors. Paste your error!"}]


def show_sources(sources):
    with st.expander(f"📎 Matched knowledge ({len(sources)})"):
        for s in sources:
            st.caption(s)


for m in st.session_state.msgs:
    with st.chat_message(m["role"]):
        st.write(m["content"])
        if m.get("sources"):
            show_sources(m["sources"])

if q := st.chat_input("Paste your error..."):
    st.session_state.msgs.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.write(q)
    with st.chat_message("assistant"):
        with st.spinner(f"Searching {len(docs)} errors..."):
            try:
                found = retriever.invoke(q)  # 1. RETRIEVE the 3 closest errors
                ans = answer_chain.invoke({"context": format_docs(found), "question": q})  # 2. GENERATE
                sources = [d.page_content for d in found]
            except Exception as exc:  # e.g. wrong key, rate limit, model name retired
                ans, sources = f"⚠️ Something went wrong: {exc}", []
        st.write(ans)
        if sources:
            show_sources(sources)
    st.session_state.msgs.append({"role": "assistant", "content": ans, "sources": sources})