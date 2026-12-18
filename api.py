import os, re, json, math
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
from enum import Enum
from datetime import datetime

import pandas as pd
import numpy as np

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# ── Optional: Claude API ──────────────────────────────────────────────────────
try:
    import anthropic
    HAS_ANTHROPIC = bool(os.environ.get("ANTHROPIC_API_KEY"))
except ImportError:
    HAS_ANTHROPIC = False


# ══════════════════════════════════════════════════════════════════════════════
# DATA MODELS
# ══════════════════════════════════════════════════════════════════════════════

GRADE_POINTS: Dict[str, float] = {
    "A+": 4.0, "A": 4.0, "A-": 3.7,
    "B+": 3.3, "B": 3.0, "B-": 2.7,
    "C+": 2.3, "C": 2.0, "C-": 1.7,
    "D":  1.0, "F": 0.0,
}

def marks_to_grade(marks: float) -> str:
    if marks >= 93: return "A+"
    if marks >= 90: return "A"
    if marks >= 87: return "A-"
    if marks >= 83: return "B+"
    if marks >= 80: return "B"
    if marks >= 77: return "B-"
    if marks >= 73: return "C+"
    if marks >= 70: return "C"
    if marks >= 67: return "C-"
    if marks >= 60: return "D"
    return "F"


class QueryIntent(Enum):
    GET_MARKS       = "marks"
    GET_GPA         = "gpa"
    COMPARE         = "compare"
    ANALYZE_TREND   = "trend"
    TOP_PERFORMERS  = "top_performers"
    FAILED_STUDENTS = "failed_students"
    PREDICT         = "prediction"
    UNKNOWN         = "unknown"


# ══════════════════════════════════════════════════════════════════════════════
# AGENT 1 — QUERY PARSER
# ══════════════════════════════════════════════════════════════════════════════

class QueryParserAgent:
    _SYSTEM = """You parse queries for a student result management system.
Return ONLY valid JSON — no prose, no markdown fences.
Schema: {"intent":"<intent>","entities":{...},"confidence":<0-1>}
Intents: marks | gpa | compare | trend | top_performers | failed_students | prediction
Entity keys (only include what is present):
  student_id (e.g. S001), student_name (string), student_name_2 (for compare),
  student_id_2 (for compare), semester (int), subject (string), limit (int)"""

    _INTENT_PATTERNS = {
        QueryIntent.GET_MARKS:       [r"marks?\s+of", r"score\s+of", r"result\s+of", r"how\s+many\s+marks", r"show\s+marks"],
        QueryIntent.GET_GPA:         [r"\bgpa\b", r"\bcgpa\b", r"grade\s+point"],
        QueryIntent.COMPARE:         [r"\bcompare\b", r"\bvs\.?\b", r"\bversus\b", r"better\s+than", r"who\s+is\s+better"],
        QueryIntent.ANALYZE_TREND:   [r"\btrend\b", r"\bprogress\b", r"semester.{0,10}semester", r"\bimprove\b", r"analyze"],
        QueryIntent.TOP_PERFORMERS:  [r"\btop\b", r"\bbest\b", r"\bhighest\b", r"\btopper\b", r"\branking\b", r"performer"],
        QueryIntent.FAILED_STUDENTS: [r"\bfail", r"\bbacklog\b"],
        QueryIntent.PREDICT:         [r"\bpredict\b", r"\bforecast\b", r"will\s+get", r"next\s+semester"],
    }

    def parse(self, query: str) -> Dict[str, Any]:
        query = query.strip()
        if not query:
            return {"intent": QueryIntent.UNKNOWN, "entities": {}, "confidence": 0.0}
        if HAS_ANTHROPIC:
            result = self._llm_parse(query)
            if result:
                return result
        return self._regex_parse(query)

    def _llm_parse(self, query: str) -> Optional[Dict]:
        try:
            client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
            msg = client.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=256,
                system=self._SYSTEM,
                messages=[{"role": "user", "content": query}],
            )
            raw = re.sub(r"```(?:json)?|```", "", msg.content[0].text).strip()
            data = json.loads(raw)
            # Map intent string → enum value
            intent_map = {e.value: e for e in QueryIntent}
            # also handle old keys like "get_marks", "analyze_trend"
            alias = {
                "get_marks": QueryIntent.GET_MARKS,
                "get_gpa": QueryIntent.GET_GPA,
                "analyze_trend": QueryIntent.ANALYZE_TREND,
                "failed_students": QueryIntent.FAILED_STUDENTS,
                "top_performers": QueryIntent.TOP_PERFORMERS,
                "prediction": QueryIntent.PREDICT,
            }
            raw_intent = data.get("intent", "unknown")
            data["intent"] = alias.get(raw_intent) or intent_map.get(raw_intent, QueryIntent.UNKNOWN)
            return data
        except Exception:
            return None

    def _regex_parse(self, query: str) -> Dict[str, Any]:
        q = query.lower()
        intent = QueryIntent.UNKNOWN
        for intent_type, patterns in self._INTENT_PATTERNS.items():
            if any(re.search(p, q) for p in patterns):
                intent = intent_type
                break
        if intent == QueryIntent.UNKNOWN:
            intent = QueryIntent.GET_MARKS
        return {"intent": intent, "entities": self._extract_entities(q), "confidence": 0.65}

    def _extract_entities(self, q: str) -> Dict[str, Any]:
        entities: Dict[str, Any] = {}

        ids = re.findall(r'\b(?:s\d{2,4}|roll\s*\d+)\b', q, re.IGNORECASE)
        if ids:
            entities["student_id"] = ids[0].upper().replace(" ", "")
            if len(ids) > 1:
                entities["student_id_2"] = ids[1].upper().replace(" ", "")

        compare_match = re.search(
            r'compare\s+([a-z][a-z\s]{1,20}?)\s+(?:and|vs\.?|versus)\s+([a-z][a-z\s]{1,20}?)(?:\s+in|\s+semester|$)', q)
        if compare_match:
            entities["student_name"]   = compare_match.group(1).strip().title()
            entities["student_name_2"] = compare_match.group(2).strip().title()
        else:
            name_match = re.search(
                r'(?:of|for|between)\s+([a-z][a-z\s]{1,20}?)(?:\s+and\s+|\s+in\s+|\s+vs|\s+semester|\s+subject|$)', q)
            if name_match:
                entities["student_name"] = name_match.group(1).strip().title()

            second = re.search(r'(?:and|vs\.?)\s+([a-z][a-z\s]{1,20}?)(?:\s+in|\s+semester|$)', q)
            if second and "student_name" in entities:
                entities["student_name_2"] = second.group(1).strip().title()

        if "student_name" not in entities:
            solo = re.search(
                r'(?:marks?|gpa|trend|predict|prediction|analyze)\s+(?:of|for)?\s*([a-z][a-z\s]{1,20}?)(?:\s+in|\s+semester|$)', q)
            if solo:
                entities["student_name"] = solo.group(1).strip().title()

        sem = re.search(r'sem(?:ester)?\s*(\d)', q)
        if sem:
            entities["semester"] = int(sem.group(1))

        subjects = ["math", "physics", "chemistry", "english", "programming",
                    "networks", "algorithms", "database", "os", "statistics"]
        for sub in subjects:
            if sub in q:
                entities["subject"] = sub.title()
                break

        top_n = re.search(r'top\s+(\d+)', q)
        if top_n:
            entities["limit"] = int(top_n.group(1))

        return entities


# ══════════════════════════════════════════════════════════════════════════════
# AGENT 2 — DATA FETCHER
# ══════════════════════════════════════════════════════════════════════════════

class DataFetcherAgent:
    def __init__(self, df: pd.DataFrame):
        self.df = df

    def fetch(self, parsed: Dict[str, Any]) -> Dict[str, Any]:
        intent: QueryIntent = parsed["intent"]
        entities: Dict      = parsed.get("entities", {})
        dispatch = {
            QueryIntent.GET_MARKS:       self._get_marks,
            QueryIntent.GET_GPA:         self._get_gpa,
            QueryIntent.COMPARE:         self._compare,
            QueryIntent.ANALYZE_TREND:   self._trend,
            QueryIntent.TOP_PERFORMERS:  self._top_performers,
            QueryIntent.FAILED_STUDENTS: self._failed_students,
            QueryIntent.PREDICT:         self._predict,
            QueryIntent.UNKNOWN:         lambda _: {"error": "I didn't understand that query. Try: 'marks of Alice' or 'top 3 in semester 2'."},
        }
        return dispatch.get(intent, dispatch[QueryIntent.UNKNOWN])(entities)

    def _resolve(self, entities: Dict, key_id="student_id", key_name="student_name") -> pd.DataFrame:
        if key_id in entities:
            sid = entities[key_id].upper().replace(" ", "")
            exact = self.df[self.df["student_id"].str.upper() == sid]
            if not exact.empty:
                return exact
        if key_name in entities:
            name = entities[key_name].strip().lower()
            exact = self.df[self.df["name"].str.lower() == name]
            if not exact.empty:
                return exact
            contains = self.df[self.df["name"].str.lower().str.contains(re.escape(name), na=False)]
            if not contains.empty:
                return contains
        return pd.DataFrame()

    def _get_marks(self, entities: Dict) -> Dict:
        rows = self._resolve(entities)
        if rows.empty:
            return {"error": "Student not found. Try a name like 'Alice' or an ID like 'S001'."}
        sem = entities.get("semester")
        if sem:
            rows = rows[rows["semester"] == sem]
            if rows.empty:
                return {"error": f"No records for semester {sem}."}
        subject = entities.get("subject")
        if subject:
            rows = rows[rows["subject"].str.lower().str.contains(subject.lower(), na=False)]
            if rows.empty:
                return {"error": f"No subject records for {subject}."}
        records = rows[["semester","subject","marks","grade","status"]].sort_values(["semester","subject"]).to_dict("records")
        return {
            "type": "marks",
            "student_name":  rows.iloc[0]["name"],
            "student_id":    rows.iloc[0]["student_id"],
            "course":        rows.iloc[0]["course"],
            "average_marks": round(float(rows["marks"].mean()), 1),
            "pass_count":    int((rows["status"] == "Pass").sum()),
            "total_count":   int(len(rows)),
            "results":       records,
        }

    def _get_gpa(self, entities: Dict) -> Dict:
        rows = self._resolve(entities)
        if rows.empty:
            return {"error": "Student not found."}
        gp  = rows["grade"].map(GRADE_POINTS).fillna(0)
        gpa = round(float(gp.mean()), 2)
        sem_gpas = rows.assign(gp=gp).groupby("semester")["gp"].mean().round(2).to_dict()
        # JSON-safe keys
        sem_gpas = {int(k): float(v) for k, v in sem_gpas.items()}
        return {
            "type": "gpa",
            "student_name":     rows.iloc[0]["name"],
            "student_id":       rows.iloc[0]["student_id"],
            "gpa":              gpa,
            "semester_gpas":    sem_gpas,
            "subjects_cleared": int((rows["status"] == "Pass").sum()),
            "total_subjects":   int(len(rows)),
        }

    def _compare(self, entities: Dict) -> Dict:
        r1 = self._resolve(entities, "student_id",   "student_name")
        r2 = self._resolve(entities, "student_id_2", "student_name_2")
        if r1.empty or r2.empty:
            return {"error": "Need two valid students to compare. e.g. 'compare Alice and Bob'."}

        def summary(rows):
            gp = rows["grade"].map(GRADE_POINTS).fillna(0)
            # Use string keys so JSON round-trip is lossless and JS can sort numerically
            sem_avg = {
                str(k): round(float(v), 1)
                for k, v in rows.groupby("semester")["marks"].mean().items()
            }
            sem_gpa = {
                str(k): round(float(v), 2)
                for k, v in rows.assign(gp=gp).groupby("semester")["gp"].mean().items()
            }
            vals = list(sem_avg.values())
            slope = 0.0
            if len(vals) >= 2:
                slope = float(np.polyfit(np.arange(len(vals)), vals, 1)[0])
            return {
                "name":       rows.iloc[0]["name"],
                "student_id": rows.iloc[0]["student_id"],
                "gpa":        round(float(gp.mean()), 2),
                "avg_marks":  round(float(rows["marks"].mean()), 1),
                "pass_rate":  round(float((rows["status"] == "Pass").mean() * 100), 1),
                "subjects":   int(len(rows)),
                "sem_avg":    sem_avg,
                "sem_gpa":    sem_gpa,
                "slope":      round(slope, 2),   # positive = improving
            }

        s1, s2 = summary(r1), summary(r2)

        # Per-subject head-to-head (only for semesters both students share)
        shared_sems = set(r1["semester"].unique()) & set(r2["semester"].unique())
        sub_wins = {"student1": 0, "student2": 0, "tied": 0, "detail": []}
        for sub in sorted(r1["subject"].unique()):
            m1_rows = r1[(r1["subject"] == sub) & (r1["semester"].isin(shared_sems))]
            m2_rows = r2[(r2["subject"] == sub) & (r2["semester"].isin(shared_sems))]
            if m1_rows.empty or m2_rows.empty:
                continue
            m1 = round(float(m1_rows["marks"].mean()), 1)
            m2 = round(float(m2_rows["marks"].mean()), 1)
            if m1 > m2 + 0.5:
                winner_sub = "student1"; sub_wins["student1"] += 1
            elif m2 > m1 + 0.5:
                winner_sub = "student2"; sub_wins["student2"] += 1
            else:
                winner_sub = "tied"; sub_wins["tied"] += 1
            sub_wins["detail"].append({
                "subject": sub, "s1_avg": m1, "s2_avg": m2, "winner": winner_sub
            })

        # Semester leaders
        sem_leaders = {}
        for sem_key in sorted(s1["sem_avg"], key=lambda x: int(x)):
            v1 = s1["sem_avg"].get(sem_key, 0)
            v2 = s2["sem_avg"].get(sem_key, 0)
            sem_leaders[sem_key] = "student1" if v1 >= v2 else "student2"

        winner = s1["name"] if s1["gpa"] >= s2["gpa"] else s2["name"]
        return {
            "type":         "compare",
            "student1":     s1,
            "student2":     s2,
            "winner":       winner,
            "sub_wins":     sub_wins,
            "sem_leaders":  sem_leaders,
        }

    def _trend(self, entities: Dict) -> Dict:
        rows = self._resolve(entities)
        if rows.empty:
            return {"error": "Student not found."}
        sem_avg = rows.groupby("semester")["marks"].mean().round(1)
        vals    = sem_avg.tolist()
        slope   = 0.0
        if len(vals) >= 2:
            x     = np.arange(len(vals))
            slope = float(np.polyfit(x, vals, 1)[0])
        if len(vals) < 2:       direction = "stable"
        elif slope > 1.5:       direction = "strongly improving"
        elif slope > 0.3:       direction = "improving"
        elif slope < -1.5:      direction = "declining sharply"
        elif slope < -0.3:      direction = "declining"
        else:                   direction = "stable"

        return {
            "type":           "trend",
            "student_name":   rows.iloc[0]["name"],
            "student_id":     rows.iloc[0]["student_id"],
            "semester_avg":   {int(k): float(v) for k, v in sem_avg.items()},
            "direction":      direction,
            "latest_average": round(float(sem_avg.iloc[-1]), 1),
            "slope":          round(slope, 2),
        }

    def _top_performers(self, entities: Dict) -> Dict:
        sem   = entities.get("semester")
        limit = int(entities.get("limit", 5))
        rows  = self.df if sem is None else self.df[self.df["semester"] == sem]
        top = (
            rows.groupby(["student_id","name"])
                .agg(avg_marks=("marks","mean"),
                     passed=("status", lambda x: int((x=="Pass").sum())),
                     total=("status","count"))
                .reset_index()
                .sort_values("avg_marks", ascending=False)
                .head(limit)
        )
        top["avg_marks"] = top["avg_marks"].round(1)
        students = []
        for _, r in top.iterrows():
            students.append({
                "student_id": r["student_id"],
                "name":       r["name"],
                "avg_marks":  float(r["avg_marks"]),
                "passed":     int(r["passed"]),
                "total":      int(r["total"]),
            })
        return {"type": "top_performers", "semester": sem or "all", "students": students}

    def _failed_students(self, entities: Dict) -> Dict:
        sem  = entities.get("semester")
        rows = self.df if sem is None else self.df[self.df["semester"] == sem]
        fail = rows[rows["status"] == "Fail"]
        summary = (
            fail.groupby(["student_id","name"])
                .agg(failed_subjects=("subject","count"),
                     failed_in=("subject", lambda x: ", ".join(sorted(x))))
                .reset_index()
                .sort_values("failed_subjects", ascending=False)
        )
        students = []
        for _, r in summary.iterrows():
            students.append({
                "student_id":      r["student_id"],
                "name":            r["name"],
                "failed_subjects": int(r["failed_subjects"]),
                "failed_in":       r["failed_in"],
            })
        return {
            "type":                  "failed_students",
            "semester":              sem or "all",
            "total":                 int(len(summary)),
            "students":              students,
            "total_failed_subjects": int(len(fail)),
        }

    def _predict(self, entities: Dict) -> Dict:
        rows = self._resolve(entities)
        if rows.empty:
            return {"error": "Student not found."}
        sem_avg = rows.groupby("semester")["marks"].mean()
        if len(sem_avg) < 2:
            return {"error": "Need at least 2 semesters of data to predict."}
        x      = np.arange(len(sem_avg))
        y      = sem_avg.values
        coeffs = np.polyfit(x, y, 1)
        pred   = float(np.clip(np.polyval(coeffs, len(sem_avg)), 0, 100))
        grade  = marks_to_grade(pred)
        return {
            "type":            "prediction",
            "student_name":    rows.iloc[0]["name"],
            "student_id":      rows.iloc[0]["student_id"],
            "past_semesters":  {int(k): round(float(v), 1) for k, v in sem_avg.items()},
            "predicted_next":  round(pred, 1),
            "predicted_grade": grade,
            "predicted_status":"Pass" if pred >= 50 else "Fail",
        }


# ══════════════════════════════════════════════════════════════════════════════
# AGENT 3 — ANALYSIS / INSIGHTS
# ══════════════════════════════════════════════════════════════════════════════

class AnalysisAgent:
    def analyze(self, data: Dict[str, Any]) -> Dict[str, Any]:
        if "error" in data:
            return data
        t = data.get("type", "")
        insights, recs = [], []

        if t == "gpa":
            gpa = data["gpa"]
            if   gpa >= 3.7: insights.append("Outstanding — top-tier performance!"); recs.append("Consider Honours or research track.")
            elif gpa >= 3.3: insights.append("Excellent GPA — keep up the momentum."); recs.append("Target any remaining B+ subjects for an A.")
            elif gpa >= 3.0: insights.append("Good standing."); recs.append("Strengthen the subjects dragging below 80%.")
            elif gpa >= 2.0: insights.append("Satisfactory — room to grow."); recs.append("Build a weekly study schedule for weak subjects.")
            else:             insights.append("Below satisfactory."); recs.append("Speak with your academic advisor this week.")

        elif t == "marks":
            results = data.get("results", [])
            if results:
                weakest   = min(results, key=lambda r: r["marks"])
                strongest = max(results, key=lambda r: r["marks"])
                insights.append(f"Strongest: {strongest['subject']} ({strongest['marks']:.0f})")
                insights.append(f"Weakest: {weakest['subject']} ({weakest['marks']:.0f})")
                insights.append(f"Average marks: {data.get('average_marks', 0):.1f}")
                if weakest["marks"] < 50:
                    recs.append(f"{weakest['subject']} is at risk — consider extra support.")
                elif data.get("average_marks", 0) >= 85:
                    recs.append("Stretch further with mock exams and harder problem sets.")

        elif t == "trend":
            d = data["direction"]
            insights.append(f"Trend: {d}")
            insights.append(f"Latest semester average: {data.get('latest_average', 0):.1f}")
            if "declining" in d:  recs.append("Identify what changed — speak to your tutor.")
            elif "improving" in d: recs.append("Stay consistent — you're on the right path!")
            else:                  recs.append("Review one subject at a time to create the next upward shift.")

        elif t == "compare":
            s1, s2 = data["student1"], data["student2"]
            diff = abs(s1["gpa"] - s2["gpa"])

            # GPA comparison
            if diff < 0.1:
                insights.append(f"Virtually identical GPAs ({s1['gpa']:.2f} vs {s2['gpa']:.2f}) — too close to call.")
            elif diff < 0.5:
                insights.append(f"Close contest — GPA gap is only {diff:.2f} points.")
            else:
                insights.append(f"{data['winner']} leads by {diff:.2f} GPA points ({s1['gpa']:.2f} vs {s2['gpa']:.2f}).")

            # Avg marks gap
            marks_diff = abs(s1["avg_marks"] - s2["avg_marks"])
            marks_leader = s1["name"] if s1["avg_marks"] >= s2["avg_marks"] else s2["name"]
            insights.append(f"{marks_leader} leads on average marks by {marks_diff:.1f} pts ({s1['avg_marks']:.1f} vs {s2['avg_marks']:.1f}).")

            # Improvement trend (slope)
            if "slope" in s1 and "slope" in s2:
                if s1["slope"] > s2["slope"] + 0.5:
                    insights.append(f"{s1['name']} is improving faster (slope +{s1['slope']:.1f} vs {s2['slope']:.1f}).")
                elif s2["slope"] > s1["slope"] + 0.5:
                    insights.append(f"{s2['name']} is improving faster (slope +{s2['slope']:.1f} vs {s1['slope']:.1f}).")
                else:
                    insights.append(f"Both students have similar improvement rates.")

            # Subject wins
            sw = data.get("sub_wins", {})
            if sw.get("detail"):
                w1, w2, tied = sw.get("student1", 0), sw.get("student2", 0), sw.get("tied", 0)
                insights.append(f"Subject wins: {s1['name']} {w1} | {s2['name']} {w2} | Tied {tied}.")
                # Find best subject for each
                s1_best = max((d for d in sw["detail"] if d["winner"] == "student1"), key=lambda x: x["s1_avg"] - x["s2_avg"], default=None)
                s2_best = max((d for d in sw["detail"] if d["winner"] == "student2"), key=lambda x: x["s2_avg"] - x["s1_avg"], default=None)
                if s1_best:
                    insights.append(f"{s1['name']}'s biggest edge: {s1_best['subject']} ({s1_best['s1_avg']:.0f} vs {s1_best['s2_avg']:.0f}).")
                if s2_best:
                    insights.append(f"{s2['name']}'s biggest edge: {s2_best['subject']} ({s2_best['s2_avg']:.0f} vs {s2_best['s1_avg']:.0f}).")

            # Pass rate gap
            pr_diff = abs(s1["pass_rate"] - s2["pass_rate"])
            if pr_diff > 10:
                pr_leader = s1["name"] if s1["pass_rate"] >= s2["pass_rate"] else s2["name"]
                recs.append(f"{pr_leader} has a {pr_diff:.0f}% higher pass rate — a clear consistency advantage.")

            recs.append(f"Use {data['winner']}'s strongest semesters as a study benchmark.")
            if diff > 1.0:
                recs.append(f"{s2['name'] if data['winner']==s1['name'] else s1['name']} should focus on GPA-heavy subjects to close the gap.")

        elif t == "top_performers":
            students = data.get("students", [])
            if students:
                leader = students[0]
                insights.append(f"Leader: {leader['name']} with {leader['avg_marks']:.1f} average marks.")
                recs.append("Use the leaderboard to identify peer mentoring opportunities.")

        elif t == "failed_students":
            total = data["total"]
            if total == 0:
                insights.append("Zero failures — excellent cohort performance!")
            elif total <= 2:
                insights.append(f"{total} student(s) need immediate support.")
                recs.append("Schedule one-on-one sessions with failing students.")
            else:
                insights.append(f"{total} students failed — review teaching approach.")
                recs.append("Consider remedial classes or topic review sessions.")
            insights.append(f"Failed subjects total: {data.get('total_failed_subjects', 0)}")

        elif t == "prediction":
            pred = data["predicted_next"]
            trend_note = "trending up!" if data["predicted_status"] == "Pass" else "at risk of failing."
            insights.append(f"Predicted score: {pred:.1f} ({data['predicted_grade']}) — {trend_note}")
            recs.append("Predictions are based on linear trend; actual results may vary.")

        return {**data, "insights": insights, "recommendations": recs, "analyzed_at": datetime.now().isoformat()}


# ══════════════════════════════════════════════════════════════════════════════
# AGENT 4 — PLAIN TEXT REPORT (no ANSI codes for the browser)
# ══════════════════════════════════════════════════════════════════════════════

class ReportAgent:
    def generate_report(self, data: Dict[str, Any]) -> str:
        if "error" in data:
            return f"Error: {data['error']}"
        t = data.get("type", "")
        lines = ["=" * 56, "  AGENTIC RESULT SYSTEM  v2.0", "=" * 56]
        if   t == "marks":          lines += self._marks(data)
        elif t == "gpa":            lines += self._gpa(data)
        elif t == "compare":        lines += self._compare(data)
        elif t == "trend":          lines += self._trend(data)
        elif t == "top_performers": lines += self._top(data)
        elif t == "failed_students":lines += self._failed(data)
        elif t == "prediction":     lines += self._predict(data)
        if data.get("insights"):
            lines += ["", "  INSIGHTS", "  " + "-"*48]
            lines += [f"  • {i}" for i in data["insights"]]
        if data.get("recommendations"):
            lines += ["", "  RECOMMENDATIONS", "  " + "-"*48]
            lines += [f"  → {r}" for r in data["recommendations"]]
        lines.append("=" * 56)
        return "\n".join(lines)

    def _bar(self, value: float, max_val: float = 100, width: int = 16) -> str:
        filled = int(round(value / max_val * width))
        return "█" * filled + "░" * (width - filled)

    def _marks(self, d):
        lines = [f"", f"  {d['student_name']}  ({d['student_id']})  —  {d['course']}"]
        cur_sem = None
        for r in d["results"]:
            if r["semester"] != cur_sem:
                cur_sem = r["semester"]
                lines.append(f"  Semester {cur_sem}")
            icon = "✔" if r["status"] == "Pass" else "✘"
            lines.append(f"  {icon} {r['subject']:<18} {self._bar(r['marks'])}  {r['marks']:>5.1f}  {r['grade']:<3}  {r['status']}")
        lines.append(f"  Avg: {d['average_marks']:.1f}  |  Passed: {d['pass_count']}/{d['total_count']}")
        return lines

    def _gpa(self, d):
        lines = [f"", f"  GPA Report — {d['student_name']}", f"  GPA: {d['gpa']:.2f} / 4.00",
                 f"  Cleared: {d['subjects_cleared']} / {d['total_subjects']} subjects", ""]
        for sem, g in sorted(d.get("semester_gpas", {}).items()):
            lines.append(f"    Sem {sem}:  {g:.2f}  {self._bar(g, 4.0)}")
        return lines

    def _compare(self, d):
        s1, s2 = d["student1"], d["student2"]
        n1, n2 = s1["name"], s2["name"]
        lines = [f"", f"  {n1}  vs  {n2}",
                 f"  {'Metric':<16} {n1:>12}   {n2:<12}",
                 "  " + "─" * 46,
                 f"  {'GPA':<16} {s1['gpa']:>12.2f}   {s2['gpa']:<12.2f}",
                 f"  {'Avg Marks':<16} {s1['avg_marks']:>12.1f}   {s2['avg_marks']:<12.1f}",
                 f"  {'Pass Rate':<16} {str(s1['pass_rate'])+'%':>12}   {str(s2['pass_rate'])+'%':<12}",
                 f"  {'Trend Slope':<16} {str(s1.get('slope',0)):>12}   {str(s2.get('slope',0)):<12}",
                 f"", f"  Winner: {d['winner']}"]

        # Semester progression side-by-side
        sem_keys = sorted(s1.get("sem_avg", {}).keys(), key=lambda x: int(x))
        if sem_keys:
            lines += ["", "  Semester Averages:"]
            for k in sem_keys:
                v1 = s1["sem_avg"].get(k, 0)
                v2 = s2["sem_avg"].get(k, 0)
                lines.append(f"    Sem {k}  {n1}: {self._bar(v1)} {v1:>5.1f}  |  {n2}: {self._bar(v2)} {v2:>5.1f}")

        # Subject wins
        sw = d.get("sub_wins", {})
        if sw.get("detail"):
            lines += ["", "  Subject Head-to-Head:"]
            for det in sw["detail"]:
                arrow = "←" if det["winner"] == "student1" else ("→" if det["winner"] == "student2" else "=")
                lines.append(f"    {det['subject']:<18} {det['s1_avg']:>5.1f}  {arrow}  {det['s2_avg']:<5.1f}")
        return lines

    def _trend(self, d):
        lines = [f"", f"  Trend — {d['student_name']}"]
        for sem, avg in sorted(d["semester_avg"].items()):
            lines.append(f"    Sem {sem}  {self._bar(avg)}  {avg:.1f}")
        lines.append(f"  Direction: {d['direction'].upper()}  |  Slope: {d['slope']:.2f}")
        return lines

    def _top(self, d):
        sem_label = f"Semester {d['semester']}" if d["semester"] != "all" else "All Semesters"
        lines = [f"", f"  Top Performers — {sem_label}"]
        medals = ["1st","2nd","3rd"] + [f"{i}th" for i in range(4, 20)]
        for i, s in enumerate(d["students"]):
            lines.append(f"  {medals[i]:4}  {s['name']:<18} {self._bar(s['avg_marks'])}  {s['avg_marks']:>5.1f}")
        return lines

    def _failed(self, d):
        sem_label = f"Semester {d['semester']}" if d["semester"] != "all" else "All Semesters"
        lines = [f"", f"  Failed Students — {sem_label}  (total: {d['total']})"]
        if not d["students"]:
            lines.append("  No failures — great cohort!")
        else:
            for s in d["students"]:
                lines.append(f"  ✘  {s['name']:<18} failed {s['failed_subjects']}  →  {s['failed_in']}")
        return lines

    def _predict(self, d):
        lines = [f"", f"  Prediction — {d['student_name']}", "  Past performance:"]
        for sem, avg in sorted(d["past_semesters"].items()):
            lines.append(f"    Sem {sem}  {self._bar(avg)}  {avg:.1f}")
        lines.append(f"  Predicted next: {d['predicted_next']:.1f}  ({d['predicted_grade']})  →  {d['predicted_status']}")
        return lines


# ══════════════════════════════════════════════════════════════════════════════
# SAMPLE DATA  (6 students × 4 semesters × 5 subjects = 120 records)
# ══════════════════════════════════════════════════════════════════════════════

def build_sample_df() -> pd.DataFrame:
    students = {
        "S001": ("Alice",   "CS", [88, 91, 93, 95]),
        "S002": ("Bob",     "CS", [48, 58, 69, 77]),
        "S003": ("Charlie", "CS", [95, 94, 96, 97]),
        "S004": ("Diana",   "CS", [72, 68, 64, 60]),
        "S005": ("Eve",     "CS", [40, 38, 62, 75]),
        "S006": ("Frank",   "CS", [80, 80, 79, 81]),
    }
    subjects = ["Mathematics","Physics","Programming","Networks","Statistics"]
    rows = []
    rng  = np.random.default_rng(seed=42)
    for sid, (name, course, sem_avgs) in students.items():
        for s_idx, sem in enumerate(range(1, 5)):
            base = sem_avgs[s_idx]
            for sub in subjects:
                noise  = int(rng.integers(-10, 11))
                marks  = float(max(0, min(100, base + noise)))
                grade  = marks_to_grade(marks)
                status = "Pass" if marks >= 50 else "Fail"
                rows.append({
                    "student_id": sid, "name": name, "course": course,
                    "semester": sem,   "subject": sub,
                    "marks": marks,    "grade": grade, "status": status,
                })
    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════════════════
# ORCHESTRATOR
# ══════════════════════════════════════════════════════════════════════════════

class AgenticResultSystem:
    def __init__(self, df: pd.DataFrame):
        self.df       = df
        self.parser   = QueryParserAgent()
        self.fetcher  = DataFetcherAgent(df)
        self.analyzer = AnalysisAgent()
        self.reporter = ReportAgent()
        self.history:  List[Dict] = []

    def process(self, query: str) -> Dict[str, Any]:
        parsed   = self.parser.parse(query)
        raw      = self.fetcher.fetch(parsed)
        analyzed = self.analyzer.analyze(raw)
        report   = self.reporter.generate_report(analyzed)
        self.history.append({
            "ts":     datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "query":  query,
            "intent": parsed["intent"].value,
            "ok":     "error" not in analyzed,
        })
        return {
            "parsed":   {"intent": parsed["intent"].value, "entities": parsed.get("entities", {}), "confidence": parsed.get("confidence", 0)},
            "fetched":  raw,
            "analysis": analyzed,
            "report":   report,
        }


# ══════════════════════════════════════════════════════════════════════════════
# FASTAPI APPLICATION
# ══════════════════════════════════════════════════════════════════════════════

app = FastAPI(title="Agentic Result System API", version="2.0")

# Allow the HTML file (file://, localhost, 127.0.0.1) to hit the API freely
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Boot ──────────────────────────────────────────────────────────────────────
DF     = build_sample_df()
SYSTEM = AgenticResultSystem(DF)
print(f"✅  Loaded {len(DF)} records | {DF['student_id'].nunique()} students | {DF['semester'].nunique()} semesters")
print(f"✅  LLM parser: {'Claude API' if HAS_ANTHROPIC else 'regex fallback'}")

# ── Request / Response schemas ────────────────────────────────────────────────
class QueryRequest(BaseModel):
    query: str

class AddStudentRequest(BaseModel):
    student_id: str
    name: str
    course: str = "CS"
    semester: int = 1
    subjects: List[Dict[str, Any]] = []


# ── Helpers ───────────────────────────────────────────────────────────────────
def _safe(v):
    """Recursively make a value JSON-safe (no NaN/Inf, no numpy types)."""
    if isinstance(v, dict):
        return {k: _safe(vv) for k, vv in v.items()}
    if isinstance(v, list):
        return [_safe(i) for i in v]
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        f = float(v)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(v, (np.ndarray,)):
        return _safe(v.tolist())
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    return v


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/api/health")
def health():
    return {
        "status":    "ok",
        "records":   int(len(DF)),
        "students":  int(DF["student_id"].nunique()),
        "semesters": sorted(DF["semester"].unique().tolist()),
    }


@app.get("/api/agents")
def agents():
    return [
        {"id": "query_parser",    "name": "Query Parser",    "role": "Understands natural-language queries using Claude API or regex fallback.",
         "highlights": ["LLM-powered intent detection", "Regex fallback for offline use", "Extracts names, IDs, semesters, subjects"]},
        {"id": "data_fetcher",    "name": "Data Fetcher",    "role": "Routes each intent to the correct DataFrame query.",
         "highlights": ["Fuzzy name matching", "Semester & subject filtering", "All 7 query types supported"]},
        {"id": "analysis_agent",  "name": "Analysis Agent",  "role": "Adds insights and recommendations to raw results.",
         "highlights": ["Contextual insights per query type", "GPA thresholds & trend direction", "Failure risk alerts"]},
        {"id": "report_agent",    "name": "Report Agent",    "role": "Formats data as clean plain-text reports (no ANSI codes).",
         "highlights": ["Mini ASCII bar charts", "Structured sections", "Works in browser & terminal"]},
    ]


@app.get("/api/students")
def get_students():
    out = []
    for sid, grp in DF.groupby("student_id"):
        out.append({
            "id":        sid,
            "name":      grp.iloc[0]["name"],
            "course":    grp.iloc[0]["course"],
            "avg_marks": round(float(grp["marks"].mean()), 1),
            "passed":    int((grp["status"] == "Pass").sum()),
            "total":     int(len(grp)),
            "semesters": sorted(grp["semester"].unique().tolist()),
        })
    return out


@app.get("/api/student-records")
def get_records():
    records = DF.to_dict("records")
    return [_safe(r) for r in records]


@app.post("/api/students")
def add_student(body: AddStudentRequest):
    global DF
    if not body.student_id or not body.name:
        raise HTTPException(status_code=400, detail="student_id and name are required.")
    if not body.subjects:
        raise HTTPException(status_code=400, detail="Provide at least one subject.")

    new_rows = []
    for s in body.subjects:
        sub   = str(s.get("subject","")).strip()
        marks = float(s.get("marks", 0))
        if not sub:
            continue
        marks  = max(0.0, min(100.0, marks))
        grade  = marks_to_grade(marks)
        status = "Pass" if marks >= 50 else "Fail"
        new_rows.append({
            "student_id": body.student_id.upper(),
            "name":       body.name.strip(),
            "course":     body.course.strip(),
            "semester":   body.semester,
            "subject":    sub,
            "marks":      marks,
            "grade":      grade,
            "status":     status,
        })

    if not new_rows:
        raise HTTPException(status_code=400, detail="No valid subjects provided.")

    new_df = pd.DataFrame(new_rows)
    DF = pd.concat([DF, new_df], ignore_index=True)
    SYSTEM.df = DF
    SYSTEM.fetcher.df = DF
    return {"message": f"Added {len(new_rows)} record(s) for {body.name}.", "count": len(new_rows)}


@app.post("/api/query")
def run_query(body: QueryRequest):
    if not body.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
    result = SYSTEM.process(body.query)
    return _safe(result)


@app.get("/api/analytics")
def analytics():
    semesters = sorted(DF["semester"].unique().tolist())

    # Subject stats
    subj = {}
    for sub, grp in DF.groupby("subject"):
        subj[sub] = {
            "average":   round(float(grp["marks"].mean()), 1),
            "pass_rate": round(float((grp["status"]=="Pass").mean()*100), 1),
            "count":     int(len(grp)),
        }

    # Failures per semester
    failures = {}
    for sem, grp in DF.groupby("semester"):
        failures[int(sem)] = int((grp["status"]=="Fail").sum())

    # Student trends
    trends = []
    for sid, grp in DF.groupby("student_id"):
        sem_avg = {int(k): round(float(v),1) for k,v in grp.groupby("semester")["marks"].mean().items()}
        trends.append({
            "student_id": sid,
            "name":       grp.iloc[0]["name"],
            "semester_avg": sem_avg,
        })

    return _safe({
        "semesters":         semesters,
        "total_students":    int(DF["student_id"].nunique()),
        "total_records":     int(len(DF)),
        "overall_pass_rate": round(float((DF["status"]=="Pass").mean()*100), 1),
        "subject_stats":     subj,
        "failures_by_semester": failures,
        "student_trends":    trends,
    })


@app.get("/api/history")
def get_history():
    return SYSTEM.history[-50:]   # last 50 queries


# ══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import uvicorn
    print("\n" + "="*56)
    print("  Agentic Result System API  —  starting on :8000")
    print("  Open the HTML dashboard, then run queries.")
    print("="*56 + "\n")
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
