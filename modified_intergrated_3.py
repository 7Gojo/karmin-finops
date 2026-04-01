import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timezone
import random
import time
import re

# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(page_title="KARMIN Autonomous Engine", layout="wide")

# =========================================================
# SESSION STATE
# =========================================================
if 'action_taken' not in st.session_state:
    st.session_state.action_taken = False
if 'undo_cache' not in st.session_state:
    st.session_state.undo_cache = []
if 'ignored_targets' not in st.session_state:
    st.session_state.ignored_targets = set()
# CHANGE 1 — Added line 23-24: track which instance was actioned
if 'actioned_target' not in st.session_state:
    st.session_state.actioned_target = None

# =========================================================
# STEP 1: UNIVERSAL INGESTOR
# =========================================================
class KarminUniversalServiceIngestor:
    """
    STEP 1A: Service Discovery / Raw Signal Ingestion
    """
    def __init__(self, provider_name="AWS", linked_account_id=None):
        self.provider = provider_name
        self.linked_account_id = linked_account_id

    def normalize_service_matrix(self, raw_payload_df):
        timestamp = datetime.now(timezone.utc).isoformat()

        grouped = raw_payload_df.groupby("ServiceName", as_index=False).agg({
            "Cost_USD": "sum",
            "CPU_Percent": "mean",
            "Traffic": "sum",
            "Actual_Val": "mean",
            "Provisioned_Cap": "mean",
            "Dependency": "max",
            "Instance_ID": "first"
        })

        grouped["Timestamp"] = timestamp
        grouped["Provider"] = self.provider
        grouped["LinkedAccountID"] = self.linked_account_id

        return grouped

# =========================================================
# STEP 2: CONTEXT PROFILER
# =========================================================
class KarminContextProfiler:
    """
    STEP 1B: Utilization, Waste, UER
    """
    def __init__(self):
        self.threshold_config = {
            "AmazonEC2": {"metric": "CPU_Percent", "healthy_floor_pct": 30.0, "critical_floor_pct": 10.0},
            "AmazonRDS": {"metric": "Connections", "healthy_floor_pct": 40.0, "critical_floor_pct": 15.0},
            "AmazonS3": {"metric": "Access_Frequency", "healthy_floor_pct": 20.0, "critical_floor_pct": 5.0}
        }

    def get_service_config(self, service):
        return self.threshold_config.get(service, {
            "metric": "Generic_Utilization",
            "healthy_floor_pct": 25.0,
            "critical_floor_pct": 10.0
        })

    def compute_utilization_pct(self, actual_val, provisioned_cap):
        if provisioned_cap <= 0:
            return 0.0
        util = (actual_val / provisioned_cap) * 100
        return max(0.0, min(util, 100.0))

    def compute_inefficiency_pct(self, utilization_pct, healthy_floor_pct):
        if utilization_pct >= healthy_floor_pct:
            return 0.0
        return ((healthy_floor_pct - utilization_pct) / healthy_floor_pct) * 100.0

    def compute_potential_waste_usd(self, cost_usd, inefficiency_pct):
        return cost_usd * (inefficiency_pct / 100.0)

    def compute_uer(self, utilization_pct, cost_usd):
        if cost_usd <= 0:
            return 0.0
        return utilization_pct / cost_usd

    def classify_status(self, utilization_pct, healthy_floor_pct, critical_floor_pct):
        if utilization_pct < critical_floor_pct:
            return "CRITICAL_WASTE_CANDIDATE"
        elif utilization_pct < healthy_floor_pct:
            return "WATCH"
        return "HEALTHY"

    def profile_batch(self, raw_payload_df):
        results = []
        for _, row in raw_payload_df.iterrows():
            config = self.get_service_config(row["ServiceName"])
            util = self.compute_utilization_pct(row["Actual_Val"], row["Provisioned_Cap"])
            ineff = self.compute_inefficiency_pct(util, config["healthy_floor_pct"])
            waste = self.compute_potential_waste_usd(row["Cost_USD"], ineff)
            uer = self.compute_uer(util, row["Cost_USD"])
            status = self.classify_status(util, config["healthy_floor_pct"], config["critical_floor_pct"])

            results.append({
                "Timestamp": row["Timestamp"],
                "ServiceName": row["ServiceName"],
                "Instance_ID": row["Instance_ID"],
                "Cost_USD": round(row["Cost_USD"], 2),
                "CPU_Percent": round(row["CPU_Percent"], 2),
                "Traffic": round(row["Traffic"], 2),
                "Actual_Val": row["Actual_Val"],
                "Provisioned_Cap": row["Provisioned_Cap"],
                "Utilization_Pct": round(util, 2),
                "Inefficiency_Pct": round(ineff, 2),
                "Potential_Waste_USD": round(waste, 2),
                "UER": round(uer, 4),
                "Dependency": row["Dependency"],
                "Status": status
            })
        return pd.DataFrame(results)

# =========================================================
# STEP 3: ENSEMBLE ANOMALY ENGINE
# =========================================================
class KarminEnsembleEngine:
    def __init__(self, z_threshold=2.0, newton_threshold=1.25, tpmad_threshold=3.0):
        self.z_threshold = z_threshold
        self.newton_threshold = newton_threshold
        self.tpmad_threshold = tpmad_threshold

    def z_score_detector(self, values):
        latest = values[-1]
        baseline = values[:-1]
        mean_val = np.mean(baseline)
        std_val = np.std(baseline)
        if std_val == 0:
            return 0.0, False
        z = (latest - mean_val) / std_val
        return round(z, 4), z > self.z_threshold

    def newton_interpolation(self, x_values, y_values, x_target):
        n = len(x_values)
        coef = np.zeros([n, n])
        coef[:, 0] = y_values
        for j in range(1, n):
            for i in range(n - 1, j - 1, -1):
                denom = x_values[i] - x_values[i - j]
                if denom == 0:
                    return float(np.mean(y_values))
                coef[i, j] = (coef[i, j - 1] - coef[i - 1, j - 1]) / denom
        prediction = coef[n - 1, n - 1]
        for i in range(n - 2, -1, -1):
            prediction = coef[i, i] + (x_target - x_values[i]) * prediction
        return float(prediction)

    def newton_detector(self, values):
        latest = values[-1]
        baseline = values[:-1]
        x = np.arange(len(baseline))
        y = np.array(baseline, dtype=float)
        predicted = self.newton_interpolation(x, y, len(baseline))
        ratio = latest / predicted if predicted > 0 else np.inf
        return round(predicted, 4), round(ratio, 4), ratio > self.newton_threshold

    def tpmad_detector(self, values):
        latest = values[-1]
        baseline = np.array(values[:-1], dtype=float)
        median_val = np.median(baseline)
        mad = np.median(np.abs(baseline - median_val))
        if mad == 0:
            return 0.0, False
        score = abs(latest - median_val) / mad
        return round(score, 4), score > self.tpmad_threshold

    def evaluate_service(self, service_history_df):
        values = service_history_df["Potential_Waste_USD"].tolist()
        if len(values) < 5:
            return None

        latest = service_history_df.iloc[-1]

        z_score, z_flag = self.z_score_detector(values)
        predicted, ratio, newton_flag = self.newton_detector(values)
        tpmad_score, tpmad_flag = self.tpmad_detector(values)

        votes = sum([z_flag, newton_flag, tpmad_flag])

        return {
            "ServiceName": latest["ServiceName"],
            "Instance_ID": latest["Instance_ID"],
            "Cost_USD": latest["Cost_USD"],
            "CPU_Percent": latest["CPU_Percent"],
            "Traffic": latest["Traffic"],
            "Potential_Waste_USD": latest["Potential_Waste_USD"],
            "UER": latest["UER"],
            "Dependency": latest["Dependency"],
            "ZScore": z_score,
            "Newton_Prediction": predicted,
            "Newton_Ratio": ratio,
            "TPMAD_Score": tpmad_score,
            "Z_Flag": z_flag,
            "Newton_Flag": newton_flag,
            "TPMAD_Flag": tpmad_flag,
            "Vote_Count": votes,
            "Anomaly": votes >= 2
        }

# =========================================================
# STEP 4: DECISION BRAIN
# =========================================================
class KarminBrain:
    def __init__(self, uer_threshold=0.30):
        self.uer_threshold = uer_threshold

    def evaluate_telemetry(self, math_data, strategy="COST"):
        if not math_data["Anomaly"]:
            return {"status": "STABLE", "intent": "NONE"}

        uer = math_data["UER"]
        deps = math_data["Dependency"]
        cost = math_data["Cost_USD"]
        instance_id = math_data["Instance_ID"]

        if uer < self.uer_threshold:
            if deps and strategy == "GREEN":
                action = "MIGRATE"
            elif deps:
                action = "RESIZE"
            else:
                action = "STOP"

            risk = "HIGH" if deps else "LOW"

            return {
                "status": "ANOMALY_CONFIRMED",
                "target_id": instance_id,
                "service": math_data["ServiceName"],
                "intent": action,
                "potential_savings": round(cost * 0.75, 2) if action != "STOP" else cost,
                "audit": {
                    "Risk": risk,
                    "Consensus": f"{math_data['Vote_Count']}/3 Match",
                    "UER": f"{uer:.3f}",
                    "CPU": f"{math_data['CPU_Percent']}%",
                    "Waste": f"${math_data['Potential_Waste_USD']}/hr"
                }
            }

        return {"status": "STABLE", "intent": "MONITOR"}

# =========================================================
# STEP 5: NARRATOR
# =========================================================
class KarminNarrator:
    def __init__(self):
        self.openers = ["Infrastructure Audit:", "Financial Leakage Identified:", "ROI Alert:", "Critical Anomaly:"]
        self.impact_verbs = ["hemorrhaging", "wasting", "draining", "bleeding"]
        self.conclusions = ["Plug the leak immediately.", "Reclaim this capital now.", "Stabilize the burn."]

    def generate_explanation(self, decision):
        if decision.get("status") == "STABLE":
            return "Systems nominal. No financial friction detected in the current telemetry stream."

        cost = decision.get("potential_savings", 0)
        uer = decision.get("audit", {}).get("UER", "0")
        inst = decision.get("target_id", "Unknown")
        action = decision.get("intent", "ACTION")

        opener = random.choice(self.openers)
        verb = random.choice(self.impact_verbs)
        end = random.choice(self.conclusions)

        if "STOP" in action:
            reasoning = f"This node behaves like a zombie resource with poor utility (UER {uer})."
        else:
            reasoning = f"Current utilization efficiency (UER {uer}) is sub-optimal for this workload."

        return f"**{opener}** Node `{inst}` is {verb} **${cost}/mo**. {reasoning} Recommended action: **{action}**. {end}"

# =========================================================
# STEP 6: ACTUATOR
# =========================================================
class KarminActuator:
    def execute_bulk(self, instances):
        time.sleep(1.0)
        return [{"id": i["id"], "action": i["intent"]} for i in instances]

    def revert_state(self, undo_cache):
        time.sleep(1.0)
        return "Infrastructure restored."

# =========================================================
# STEP 7: NLP
# =========================================================
def process_nlp(user_text, decisions, narrator):
    text = user_text.lower()
    instance_id = re.search(r"i-[a-z0-9]{6,20}", text)
    instance_id = instance_id.group(0) if instance_id else None

    if any(w in text for w in ["bill", "cost", "spending", "money"]):
        total_leak = sum(d['potential_savings'] for d in decisions if d.get("status") == "ANOMALY_CONFIRMED")
        return {"human_summary": f"Audit complete. Current financial gravity: **${total_leak}/mo** recoverable."}

    if instance_id:
        item = next((d for d in decisions if d.get("target_id") == instance_id), None)
        if item:
            item["human_summary"] = narrator.generate_explanation(item)
            return item

    return {"human_summary": "Incomplete telemetry request. Provide an Instance ID or ask about the bill."}

# =========================================================
# MOCK DATA GENERATION
# =========================================================
def generate_mock_raw_payload():
    return pd.DataFrame([
        {"ServiceName": "AmazonEC2", "Cost_USD": round(random.uniform(40, 50), 2), "CPU_Percent": random.randint(2, 15), "Traffic": random.randint(300, 700), "Actual_Val": 5, "Provisioned_Cap": 100, "Dependency": False, "Instance_ID": "i-0abc123"},
        {"ServiceName": "AmazonRDS", "Cost_USD": round(random.uniform(18, 22), 2), "CPU_Percent": random.randint(20, 50), "Traffic": random.randint(200, 500), "Actual_Val": 25, "Provisioned_Cap": 100, "Dependency": False, "Instance_ID": "i-0def456"},
        {"ServiceName": "AmazonS3",  "Cost_USD": round(random.uniform(11, 13), 2), "CPU_Percent": random.randint(60, 90), "Traffic": random.randint(800, 1500), "Actual_Val": 85, "Provisioned_Cap": 100, "Dependency": True, "Instance_ID": "i-0ghi789"},
    ])

def generate_mock_history(current_profile_df):
    records = []
    for _, row in current_profile_df.iterrows():
        for i in range(4):
            baseline_waste = max(0.5, row["Potential_Waste_USD"] * random.uniform(0.15, 0.4))
            records.append({
                "ServiceName": row["ServiceName"],
                "Instance_ID": row["Instance_ID"],
                "Cost_USD": row["Cost_USD"] * random.uniform(0.9, 1.0),
                "CPU_Percent": row["CPU_Percent"] * random.uniform(1.0, 1.2),
                "Traffic": row["Traffic"] * random.uniform(0.8, 1.1),
                "Potential_Waste_USD": baseline_waste,
                "UER": row["UER"] * random.uniform(1.2, 1.6),
                "Dependency": row["Dependency"]
            })
        records.append(row.to_dict())
    return pd.DataFrame(records)

# =========================================================
# APP EXECUTION
# =========================================================
st.title("☁️ KARMIN Autonomous Cloud Cost Intelligence")

strategy = st.sidebar.radio("Optimization Strategy", ["COST", "GREEN"])

# Step 1 + 2
raw_payload = generate_mock_raw_payload()
ingestor = KarminUniversalServiceIngestor(provider_name="AWS", linked_account_id="123456789012")
normalized_df = ingestor.normalize_service_matrix(raw_payload)

profiler = KarminContextProfiler()
profile_df = profiler.profile_batch(normalized_df)

# History for Step 3
history_df = generate_mock_history(profile_df)

# Step 3
ensemble = KarminEnsembleEngine()
results = []
for svc in history_df["ServiceName"].unique():
    svc_df = history_df[history_df["ServiceName"] == svc]
    out = ensemble.evaluate_service(svc_df)
    if out:
        results.append(out)

ensemble_df = pd.DataFrame(results)

# Step 4
brain = KarminBrain()
narrator = KarminNarrator()
actuator = KarminActuator()

decisions = [brain.evaluate_telemetry(row, strategy) for _, row in ensemble_df.iterrows()]
anomalies = [d for d in decisions if d.get("status") == "ANOMALY_CONFIRMED"]
total_savings = sum(d["potential_savings"] for d in anomalies)

# =========================================================
# TOP DASHBOARD
# =========================================================
col1, col2, col3 = st.columns(3)
col1.metric("Potential Monthly Savings", f"${total_savings}")
col2.metric("Active Anomalies", len(anomalies))
col3.metric("Services Monitored", len(profile_df))

st.divider()

# =========================================================
# CLOUD GUARDIAN PANEL
# =========================================================
st.subheader("📊 Incoming Cloud Metrics")
st.dataframe(profile_df[[
    "ServiceName", "Cost_USD", "CPU_Percent", "Traffic",
    "Utilization_Pct", "Potential_Waste_USD", "UER", "Status"
]], use_container_width=True)

# =========================================================
# ANALYSIS PANEL
# =========================================================
st.subheader("🔍 Analysis")
for d in anomalies:
    # CHANGE 2 — Lines 301-305: replaced single st.error() with conditional check.
    # If this anomaly's instance was already actioned, show green confirmation instead of red alert.
    if st.session_state.action_taken and d.get("target_id") == st.session_state.actioned_target:
        st.success(f"✅ Action executed on `{d['target_id']}` — instance stopped.")
    else:
        st.error(narrator.generate_explanation(d))

# =========================================================
# HITL ACTION PANEL
# =========================================================
if anomalies and not st.session_state.action_taken:
    top = anomalies[0]
    st.subheader("👨‍💻 Human Decision Panel")
    col1, col2 = st.columns(2)

    with col1:
        if st.button(f"✅ Approve {top['intent']}"):
            st.session_state.undo_cache = actuator.execute_bulk([{"id": top["target_id"], "intent": top["intent"]}])
            st.session_state.action_taken = True
            st.session_state.actioned_target = top["target_id"]  # CHANGE 3 — Line 318: store the actioned instance ID
            st.success("Action Approved")
            st.rerun()

    with col2:
        if st.button("❌ Ignore"):
            st.warning("Ignored by user")

elif st.session_state.action_taken:
    st.success("Remediation complete.")
    if st.button("↩️ Undo Last Action"):
        actuator.revert_state(st.session_state.undo_cache)
        st.session_state.action_taken = False
        st.session_state.actioned_target = None  # CHANGE 4 — Line 327: clear actioned target on undo
        st.success("Action reverted.")
        st.rerun()

# =========================================================
# EFFICIENCY PANEL
# =========================================================
st.subheader("💡 Efficiency Analysis")
for _, row in profile_df.iterrows():
    efficiency = row["Traffic"] / row["Cost_USD"] if row["Cost_USD"] > 0 else 0
    st.write(f"**{row['ServiceName']}** → Efficiency Score: `{efficiency:.2f}`")
    if efficiency < 15:
        st.warning(f"{row['ServiceName']}: Low efficiency → Reduce / Resize")
    else:
        st.success(f"{row['ServiceName']}: High efficiency → Protect")

# =========================================================
# TABS
# =========================================================
tab1, tab2, tab3 = st.tabs(["🛡️ Triage", "🧠 Ensemble Engine", "💻 NLP Terminal"])

with tab1:
    for d in anomalies:
        with st.expander(f"Audit: {d['target_id']} (${d['potential_savings']}/mo)"):
            st.write(narrator.generate_explanation(d))
            st.json(d["audit"])

with tab2:
    st.dataframe(ensemble_df, use_container_width=True)

with tab3:
    query = st.chat_input("Command Karmin (e.g., 'Check i-0abc123' or 'bill status')")
    if query:
        st.chat_message("user").write(query)
        res = process_nlp(query, decisions, narrator)
        st.chat_message("assistant").write(res["human_summary"])