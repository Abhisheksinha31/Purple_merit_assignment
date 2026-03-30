"""
pipeline/ingest.py
------------------
Fetch and clean curated Berkeley catalog/program/policy sources.

Goals:
  - Keep sources genuine and directly related to course planning
  - Remove 404 pages and website footer/social boilerplate
  - Reach assignment corpus size target (30k+ words)
  - Preserve retrieval quality by marking broad pages as reference material
"""

import json
import os
import re
import time

import requests
from bs4 import BeautifulSoup

os.makedirs("data/raw/courses", exist_ok=True)
os.makedirs("data/raw/programs", exist_ok=True)
os.makedirs("data/raw/policies", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)

SOURCES = [
    # --- Core course pages -------------------------------------------------
    {
        "id": "CS61A",
        "title": "CS 61A - Structure and Interpretation of Computer Programs",
        "url": "https://undergraduate.catalog.berkeley.edu/courses/1044241",
        "type": "course",
        "course_code": "CS 61A",
        "retrieval_group": "core",
    },
    {
        "id": "CS61B",
        "title": "CS 61B - Data Structures",
        "url": "https://undergraduate.catalog.berkeley.edu/courses/1044261",
        "type": "course",
        "course_code": "CS 61B",
        "retrieval_group": "core",
    },
    {
        "id": "CS61BL",
        "title": "CS 61BL - Data Structures (Lab-Based)",
        "url": "https://undergraduate.catalog.berkeley.edu/courses/1044271",
        "type": "course",
        "course_code": "CS 61BL",
        "retrieval_group": "core",
    },
    {
        "id": "CS61C",
        "title": "CS 61C - Great Ideas of Computer Architecture",
        "url": "https://undergraduate.catalog.berkeley.edu/courses/1044281",
        "type": "course",
        "course_code": "CS 61C",
        "retrieval_group": "core",
    },
    {
        "id": "CS61CL",
        "title": "CS 61CL - Great Ideas of Computer Architecture (Lab-Based)",
        "url": "https://undergraduate.catalog.berkeley.edu/courses/1044291",
        "type": "course",
        "course_code": "CS 61CL",
        "retrieval_group": "core",
    },
    {
        "id": "CS70",
        "title": "CS 70 - Discrete Mathematics and Probability Theory",
        "url": "https://undergraduate.catalog.berkeley.edu/courses/1044331",
        "type": "course",
        "course_code": "CS 70",
        "retrieval_group": "core",
    },
    {
        "id": "CS161",
        "title": "CS 161 - Computer Security",
        "url": "https://undergraduate.catalog.berkeley.edu/courses/1042751",
        "type": "course",
        "course_code": "CS 161",
        "retrieval_group": "core",
    },
    {
        "id": "CS162",
        "title": "CS 162 - Operating Systems and System Programming",
        "url": "https://undergraduate.catalog.berkeley.edu/courses/1042761",
        "type": "course",
        "course_code": "CS 162",
        "retrieval_group": "core",
    },
    {
        "id": "CS164",
        "title": "CS 164 - Programming Languages and Compilers",
        "url": "https://undergraduate.catalog.berkeley.edu/courses/1042771",
        "type": "course",
        "course_code": "CS 164",
        "retrieval_group": "core",
    },
    {
        "id": "CS168",
        "title": "CS 168 - Introduction to the Internet",
        "url": "https://undergraduate.catalog.berkeley.edu/courses/1042791",
        "type": "course",
        "course_code": "CS 168",
        "retrieval_group": "core",
    },
    {
        "id": "CS169",
        "title": "CS 169 - Software Engineering",
        "url": "https://undergraduate.catalog.berkeley.edu/courses/1042801",
        "type": "course",
        "course_code": "CS 169",
        "retrieval_group": "core",
    },
    {
        "id": "CS170",
        "title": "CS 170 - Efficient Algorithms and Intractable Problems",
        "url": "https://undergraduate.catalog.berkeley.edu/courses/1042811",
        "type": "course",
        "course_code": "CS 170",
        "retrieval_group": "core",
    },
    {
        "id": "CS184",
        "title": "CS 184 - Computer Graphics and Imaging",
        "url": "https://undergraduate.catalog.berkeley.edu/courses/1042851",
        "type": "course",
        "course_code": "CS 184",
        "retrieval_group": "core",
    },
    {
        "id": "CS186",
        "title": "CS 186 - Introduction to Database Systems",
        "url": "https://undergraduate.catalog.berkeley.edu/courses/1042861",
        "type": "course",
        "course_code": "CS 186",
        "retrieval_group": "core",
    },
    {
        "id": "CS188",
        "title": "CS 188 - Introduction to Artificial Intelligence",
        "url": "https://undergraduate.catalog.berkeley.edu/courses/1042871",
        "type": "course",
        "course_code": "CS 188",
        "retrieval_group": "core",
    },
    {
        "id": "CS189",
        "title": "CS 189 - Introduction to Machine Learning",
        "url": "https://undergraduate.catalog.berkeley.edu/courses/1042881",
        "type": "course",
        "course_code": "CS 189",
        "retrieval_group": "core",
    },
    {
        "id": "DATAC100",
        "title": "DATA C100 - Principles and Techniques of Data Science",
        "url": "https://undergraduate.catalog.berkeley.edu/courses/1480473",
        "type": "course",
        "course_code": "DATA C100",
        "retrieval_group": "core",
    },
    {
        "id": "DATAC182",
        "title": "DATA C182 - Deep Neural Networks",
        "url": "https://undergraduate.catalog.berkeley.edu/courses/1571263",
        "type": "course",
        "course_code": "DATA C182",
        "retrieval_group": "core",
    },
    {
        "id": "DATAC101",
        "title": "DATA C101 - Data Engineering",
        "url": "https://undergraduate.catalog.berkeley.edu/courses/1618851",
        "type": "course",
        "course_code": "DATA C101",
        "retrieval_group": "core",
    },
    {
        "id": "DATAC200",
        "title": "DATA C200 - Data Science for Social Science",
        "url": "https://undergraduate.catalog.berkeley.edu/courses/1561323",
        "type": "course",
        "course_code": "DATA C200",
        "retrieval_group": "core",
    },
    {
        "id": "STATC100",
        "title": "STAT C100 - Principles of Data Science",
        "url": "https://undergraduate.catalog.berkeley.edu/courses/1480471",
        "type": "course",
        "course_code": "STAT C100",
        "retrieval_group": "core",
    },
    {
        "id": "STATC102",
        "title": "STAT C102 - Data, Inference, and Decisions",
        "url": "https://undergraduate.catalog.berkeley.edu/courses/1583263",
        "type": "course",
        "course_code": "STAT C102",
        "retrieval_group": "core",
    },
    {
        "id": "COMPSCIC100",
        "title": "COMPSCI C100 - Principles of Data Science",
        "url": "https://undergraduate.catalog.berkeley.edu/courses/1480472",
        "type": "course",
        "course_code": "COMPSCI C100",
        "retrieval_group": "core",
    },
    {
        "id": "EECSC106A",
        "title": "EECS C106A - Introduction to Robotics",
        "url": "https://undergraduate.catalog.berkeley.edu/courses/1547841",
        "type": "course",
        "course_code": "EECS C106A",
        "retrieval_group": "core",
    },

    # --- Additional prerequisite / dependency pages ------------------------
    {
        "id": "MATH1A",
        "title": "MATH 1A - Calculus",
        "url": "https://undergraduate.catalog.berkeley.edu/courses/1144961",
        "type": "course",
        "course_code": "MATH 1A",
        "retrieval_group": "core",
    },
    {
        "id": "MATH52",
        "title": "MATH 52 - Calculus II",
        "url": "https://undergraduate.catalog.berkeley.edu/courses/1145002",
        "type": "course",
        "course_code": "MATH 52",
        "retrieval_group": "supplemental",
    },
    {
        "id": "MATH53",
        "title": "MATH 53 - Multivariable Calculus",
        "url": "https://undergraduate.catalog.berkeley.edu/courses/1147021",
        "type": "course",
        "course_code": "MATH 53",
        "retrieval_group": "core",
    },
    {
        "id": "MATH54",
        "title": "MATH 54 - Linear Algebra and Differential Equations",
        "url": "https://undergraduate.catalog.berkeley.edu/courses/1147051",
        "type": "course",
        "course_code": "MATH 54",
        "retrieval_group": "core",
    },
    {
        "id": "MATH55",
        "title": "MATH 55 - Discrete Mathematics",
        "url": "https://undergraduate.catalog.berkeley.edu/courses/1147081",
        "type": "course",
        "course_code": "MATH 55",
        "retrieval_group": "supplemental",
    },
    {
        "id": "STAT20",
        "title": "STAT 20 - Introduction to Probability and Statistics",
        "url": "https://undergraduate.catalog.berkeley.edu/courses/1220421",
        "type": "course",
        "course_code": "STAT 20",
        "retrieval_group": "core",
    },
    {
        "id": "STAT134",
        "title": "STAT 134 - Concepts of Probability",
        "url": "https://undergraduate.catalog.berkeley.edu/courses/1220231",
        "type": "course",
        "course_code": "STAT 134",
        "retrieval_group": "core",
    },
    {
        "id": "DATAC8",
        "title": "DATA C8 - Foundations of Data Science",
        "url": "https://undergraduate.catalog.berkeley.edu/courses/1245674",
        "type": "course",
        "course_code": "DATA C8",
        "retrieval_group": "core",
    },
    {
        "id": "EECS16A",
        "title": "EECS 16A - Foundations of Signals, Dynamical Systems, and Information Processing",
        "url": "https://undergraduate.catalog.berkeley.edu/courses/1063272",
        "type": "course",
        "course_code": "EECS 16A",
        "retrieval_group": "core",
    },
    {
        "id": "EECS16B",
        "title": "EECS 16B - Introduction to Circuits and Devices",
        "url": "https://undergraduate.catalog.berkeley.edu/courses/1063282",
        "type": "course",
        "course_code": "EECS 16B",
        "retrieval_group": "core",
    },
    {
        "id": "PHYS7A",
        "title": "PHYSICS 7A - Physics for Scientists and Engineers",
        "url": "https://undergraduate.catalog.berkeley.edu/courses/1184911",
        "type": "course",
        "course_code": "PHYSICS 7A",
        "retrieval_group": "supplemental",
    },
    {
        "id": "PHYS7B",
        "title": "PHYSICS 7B - Physics for Scientists and Engineers",
        "url": "https://undergraduate.catalog.berkeley.edu/courses/1184921",
        "type": "course",
        "course_code": "PHYSICS 7B",
        "retrieval_group": "supplemental",
    },

    # --- Additional CS upper division pages -------------------------------
    {
        "id": "COMPSCI152",
        "title": "COMPSCI 152 - Computer Architecture and Engineering",
        "url": "https://undergraduate.catalog.berkeley.edu/courses/1042721",
        "type": "course",
        "course_code": "COMPSCI 152",
        "retrieval_group": "core",
    },
    {
        "id": "COMPSCI160",
        "title": "COMPSCI 160 - User Interface Design and Development",
        "url": "https://undergraduate.catalog.berkeley.edu/courses/1042741",
        "type": "course",
        "course_code": "COMPSCI 160",
        "retrieval_group": "supplemental",
    },
    {
        "id": "COMPSCI171",
        "title": "COMPSCI 171 - Cryptography",
        "url": "https://undergraduate.catalog.berkeley.edu/courses/1585661",
        "type": "course",
        "course_code": "COMPSCI 171",
        "retrieval_group": "supplemental",
    },
    {
        "id": "COMPSCI172",
        "title": "COMPSCI 172 - Computability and Complexity",
        "url": "https://undergraduate.catalog.berkeley.edu/courses/1042821",
        "type": "course",
        "course_code": "COMPSCI 172",
        "retrieval_group": "supplemental",
    },
    {
        "id": "COMPSCI174",
        "title": "COMPSCI 174 - Combinatorics and Discrete Probability",
        "url": "https://undergraduate.catalog.berkeley.edu/courses/1042831",
        "type": "course",
        "course_code": "COMPSCI 174",
        "retrieval_group": "supplemental",
    },
    {
        "id": "COMPSCI176",
        "title": "COMPSCI 176 - Algorithms for Computational Biology",
        "url": "https://undergraduate.catalog.berkeley.edu/courses/1042841",
        "type": "course",
        "course_code": "COMPSCI 176",
        "retrieval_group": "supplemental",
    },
    {
        "id": "COMPSCI180",
        "title": "COMPSCI 180 - Intro to Computer Vision and Computational Photography",
        "url": "https://undergraduate.catalog.berkeley.edu/courses/1634921",
        "type": "course",
        "course_code": "COMPSCI 180",
        "retrieval_group": "supplemental",
    },
    {
        "id": "COMPSCI185",
        "title": "COMPSCI 185 - Deep Reinforcement Learning, Decision Making, and Control",
        "url": "https://undergraduate.catalog.berkeley.edu/courses/1644321",
        "type": "course",
        "course_code": "COMPSCI 185",
        "retrieval_group": "supplemental",
    },
    {
        "id": "COMPSCI195",
        "title": "COMPSCI 195 - Social Implications of Computer Technology",
        "url": "https://undergraduate.catalog.berkeley.edu/courses/1042921",
        "type": "course",
        "course_code": "COMPSCI 195",
        "retrieval_group": "supplemental",
    },

    # --- Broad reference page (split into course-specific docs) ----------
    {
        "id": "CS_COURSES_EECS",
        "title": "EECS CS Courses Overview",
        "url": "https://www2.eecs.berkeley.edu/Courses/CS/",
        "type": "course",
        "retrieval_group": "reference",
        "split_overview": True,
    },

    # --- Program requirement pages ---------------------------------------
    {
        "id": "CS_BA_PROGRAM",
        "title": "Computer Science BA - Undergraduate Program",
        "url": "https://eecs.berkeley.edu/academics/undergraduate/cs-ba/",
        "type": "program",
        "retrieval_group": "core",
    },
    {
        "id": "EECS_BS_PROGRAM",
        "title": "EECS Major (BS) - Degree Requirements",
        "url": "https://engineering.berkeley.edu/students/undergraduate-guide/degree-requirements/major-programs/electrical-engineering-computer-sciences/",
        "type": "program",
        "retrieval_group": "core",
    },
    {
        "id": "MAJOR_MINOR_REQS",
        "title": "Major and Minor Requirements - UC Berkeley",
        "url": "https://undergraduate.catalog.berkeley.edu/earning-your-degree/major-minor-requirements",
        "type": "program",
        "retrieval_group": "supplemental",
    },

    # --- Academic policies ------------------------------------------------
    {
        "id": "POLICY_GRADES",
        "title": "Academic Policy - Grades",
        "url": "https://undergraduate.catalog.berkeley.edu/policies/grades",
        "type": "policy",
        "retrieval_group": "core",
    },
    {
        "id": "POLICY_UNITS_COURSES",
        "title": "Academic Policy - Courses and Units",
        "url": "https://undergraduate.catalog.berkeley.edu/policies/units-courses",
        "type": "policy",
        "retrieval_group": "core",
    },
    {
        "id": "POLICY_DEGREE_PROGRESS",
        "title": "Academic Policy - Degree Progress",
        "url": "https://undergraduate.catalog.berkeley.edu/policies/degree-progress",
        "type": "policy",
        "retrieval_group": "core",
    },
    {
        "id": "POLICY_GPA_UNITS",
        "title": "Academic Policy - Units and GPA",
        "url": "https://undergraduate.catalog.berkeley.edu/earning-your-degree/university-campus-requirements/units-gpa",
        "type": "policy",
        "retrieval_group": "core",
    },
    {
        "id": "POLICY_OVERVIEW",
        "title": "Overview of Academic Policies",
        "url": "https://undergraduate.catalog.berkeley.edu/policies/overview",
        "type": "policy",
        "retrieval_group": "supplemental",
    },
]

NOISE_SUBSTRINGS = [
    "facebook",
    "instagram",
    "youtube",
    "twitter",
    "medium",
    "privacy policy",
    "accessibility",
    "media inquiries",
    "websites a-z",
    "directory",
    "cal athletics",
    "libraries",
    "berkeley inspire",
    "copyright",
    "additional links",
]

NOISE_PREFIXES = [
    "Skip to",
    "UC Berkeley",
    "Visit",
    "Jobs",
    "News",
    "Events",
    "Give",
    "Map",
    "Contact Us",
]


def normalize_course_code(code: str) -> str:
    return re.sub(r"\s+", " ", code.upper().strip())


def filter_noise_lines(lines: list[str]) -> list[str]:
    cleaned = []
    for line in lines:
        l = line.strip()
        if not l:
            continue
        ll = l.lower()
        if any(token in ll for token in NOISE_SUBSTRINGS):
            continue
        if any(l.startswith(prefix) for prefix in NOISE_PREFIXES):
            continue
        cleaned.append(l)
    return cleaned


def fetch_and_clean(url: str) -> str:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (compatible; CoursePlannerBot/1.0; "
            "+mailto:student@berkeley.edu)"
        )
    }
    try:
        response = requests.get(url, headers=headers, timeout=20)
        response.raise_for_status()
    except requests.RequestException as exc:
        print(f"  [WARNING] Failed to fetch {url}: {exc}")
        return ""

    soup = BeautifulSoup(response.text, "lxml")
    for tag in soup(
        ["nav", "footer", "script", "style", "header", "aside", "form", "button", "meta", "noscript"]
    ):
        tag.decompose()

    for tag in soup.find_all(
        class_=lambda c: c
        and any(kw in c.lower() for kw in ["cookie", "banner", "popup", "modal", "menu"])
    ):
        tag.decompose()

    text = soup.get_text(separator="\n", strip=True)
    lines = filter_noise_lines([line.strip() for line in text.splitlines()])
    cleaned = "\n".join(lines)

    preview = cleaned[:1200].lower()
    if "404" in preview and "page not found" in cleaned.lower():
        return ""

    return cleaned


def split_cs_overview_into_docs(source: dict, text: str, known_course_codes: set[str]) -> list[dict]:
    """
    Convert the long EECS CS overview page into course-specific supplemental docs.
    This keeps the source genuine while reducing retrieval noise from one giant page.
    """
    docs = []
    pattern = re.compile(r"(?m)^CS\s+([A-Z]?\d+[A-Z]?)\.\s+(.+)$")
    matches = list(pattern.finditer(text))
    if not matches:
        return docs

    for idx, match in enumerate(matches):
        start = match.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        section = text[start:end].strip()
        if len(section.split()) < 60:
            continue

        token = match.group(1).upper()
        course_code = normalize_course_code(f"CS {token}")
        if course_code in known_course_codes:
            continue

        course_name = match.group(2).strip()
        doc_id = f"CSREF_{token.replace(' ', '')}"
        docs.append(
            {
                "id": doc_id,
                "title": f"{course_code} - {course_name}",
                "url": source["url"],
                "type": "course",
                "course_code": course_code,
                "retrieval_group": "reference",
                "text": section,
                "word_count": len(section.split()),
            }
        )
        known_course_codes.add(course_code)

    return docs


def ingest_all():
    docs = []
    known_course_codes = set()
    total = len(SOURCES)

    for i, source in enumerate(SOURCES, 1):
        print(f"[{i}/{total}] Fetching: {source['id']} - {source['url']}")
        text = fetch_and_clean(source["url"])

        if not text:
            print(f"  [SKIP] Empty/invalid content for {source['id']}")
            continue

        type_dir = {
            "course": "courses",
            "program": "programs",
            "policy": "policies",
        }.get(source["type"], "misc")
        os.makedirs(f"data/raw/{type_dir}", exist_ok=True)
        raw_path = f"data/raw/{type_dir}/{source['id']}.txt"
        with open(raw_path, "w", encoding="utf-8") as file:
            file.write(f"SOURCE: {source['url']}\nTITLE: {source['title']}\n\n{text}")

        if source.get("split_overview"):
            full_doc = {
                "id": f"{source['id']}_FULL",
                "title": f"{source['title']} (Full Reference)",
                "url": source["url"],
                "type": "course",
                "course_code": None,
                "retrieval_group": "reference",
                "text": text,
                "word_count": len(text.split()),
            }
            docs.append(full_doc)

            generated_docs = split_cs_overview_into_docs(source, text, known_course_codes)
            docs.extend(generated_docs)
            words = full_doc["word_count"] + sum(doc["word_count"] for doc in generated_docs)
            print(
                f"  [OK] built 1 full reference doc and split {source['id']} into {len(generated_docs)} course docs "
                f"({words} words total)"
            )
            time.sleep(1.0)
            continue

        doc = {
            "id": source["id"],
            "title": source["title"],
            "url": source["url"],
            "type": source["type"],
            "course_code": source.get("course_code"),
            "retrieval_group": source.get("retrieval_group", "core"),
            "text": text,
            "word_count": len(text.split()),
        }
        docs.append(doc)

        if doc["type"] == "course" and doc.get("course_code"):
            known_course_codes.add(normalize_course_code(doc["course_code"]))

        print(f"  [OK] {doc['word_count']} words saved to {raw_path}")
        time.sleep(1.0)

    output_path = "data/processed/docs.json"
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(docs, file, indent=2, ensure_ascii=False)

    total_words = sum(doc["word_count"] for doc in docs)
    by_type = {}
    by_group = {}
    for doc in docs:
        by_type[doc["type"]] = by_type.get(doc["type"], 0) + 1
        group = doc.get("retrieval_group", "core")
        by_group[group] = by_group.get(group, 0) + 1

    print(f"\n{'=' * 50}")
    print(f"Ingested {len(docs)} documents")
    print(f"By type: {by_type}")
    print(f"By retrieval group: {by_group}")
    print(f"Total word count: {total_words:,}")
    print(f"Saved to: {output_path}")

    if total_words < 30000:
        print(f"\n[WARNING] Total words ({total_words:,}) < 30,000 requirement")
    else:
        print("[OK] Word count requirement met (30,000+ words)")


if __name__ == "__main__":
    ingest_all()
