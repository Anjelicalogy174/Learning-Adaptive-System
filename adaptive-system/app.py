from flask import Flask, render_template, request, send_file
import joblib
import pandas as pd
import numpy as np
import os
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# =========================
# LOAD MODELS
# =========================
kmeans = joblib.load("kmeans.pkl")
scaler = joblib.load("scaler.pkl")
features = joblib.load("features.pkl")

# =========================
# LOAD DATA
# =========================
module_df = pd.read_csv("module_data.csv")
learner_df = pd.read_csv("learner_data.csv")

module_df.rename(columns={"Track": "track"}, inplace=True)

track_map = {
    "Basic Literacy Program": "BLP",
    "Accreditation & Equivalency": "AE",
    "Life Skills": "LS"
}
module_df["track"] = module_df["track"].map(track_map)
module_df = module_df.dropna(subset=["track"])

# =========================
# INIT DEFAULTS
# =========================
if "attempts" not in learner_df.columns:
    learner_df["attempts"] = 1

if "status" not in learner_df.columns:
    learner_df["status"] = "Ongoing"

if "track" not in learner_df.columns:
    learner_df["track"] = "BLP"

cluster_map = {
    0: "Intermediate Pathway",
    1: "Basic Literacy Pathway",
    2: "Advanced Learning Pathway"
}

# =========================
# MODEL
# =========================
def hybrid_recommendation(input_data, track):

    scaled = scaler.transform(input_data)
    cluster_num = kmeans.predict(scaled)[0]

    filtered = module_df[module_df["track"] == track]

    if len(filtered) < 5:
        filtered = module_df.copy()

    filtered = filtered.sample(frac=1)

    learner_vec = input_data[:, [0,3,2]]
    module_features = filtered[["difficulty_score","motivation_req","engagement_req"]]

    similarity = cosine_similarity(learner_vec, module_features)
    top_idx = np.argsort(similarity[0])[-12:]

    return filtered.iloc[top_idx]

# =========================
# BUILD PATHWAY
# =========================
def build_pathway(df):
    return [
        {
            "week": f"Week {i+1}",
            "module": row["Module"],
            "status": "Pending"
        }
        for i, (_, row) in enumerate(df.iterrows())
    ]

# =========================
# SAVE REPORT (CSV)
# =========================
def save_report(learner_id, learner, pathway):

    if not os.path.exists("reports"):
        os.makedirs("reports")

    rows = []

    for p in pathway:
        rows.append({
            "learner_id": learner_id,
            "week": p["week"],
            "module": p["module"],
            "status": p.get("status", "Pending"),
            "track": learner["track"],
            "attempts": learner["attempts"]
        })

    df_report = pd.DataFrame(rows)
    df_report.to_csv(os.path.join("reports", f"learner_{learner_id}.csv"), index=False)

# =========================
# ADMIN ROUTE
# =========================
@app.route("/admin", methods=["GET","POST"])
def admin():

    selected_id = request.args.get("learner_id", 0, type=int)
    learner = learner_df.iloc[selected_id]

    input_data = learner[features].values.reshape(1,-1).copy()
    track = learner["track"]

    df = hybrid_recommendation(input_data, track)
    pathway = build_pathway(df)

    previous_pathway = None
    message = None
    updated = False

    # ADAPTATION MESSAGE
    if learner["attempts"] == 1:
        adaptation_reason = "Initial pathway generated based on learner profile."
    elif learner["attempts"] == 2:
        adaptation_reason = "One failed attempt detected. Pathway adjusted."
    else:
        adaptation_reason = "Multiple failed attempts detected. Pathway simplified."

    if request.method == "POST":

        updated = True
        previous_pathway = [p.copy() for p in pathway]

        # TRACK
        new_track = request.form.get("track")
        if new_track:
            learner_df.loc[selected_id, "track"] = new_track
            track = new_track

        # STATUS
        status = request.form.get("status")
        if status:
            learner_df.loc[selected_id, "status"] = status
            if status == "Fail":
                learner_df.loc[selected_id, "attempts"] += 1

        # WEEKLY STATUS
        for i in range(len(pathway)):
            s = request.form.get(f"week_status_{i}")
            if s:
                pathway[i]["status"] = s

        failed = any(p["status"] == "Fail" for p in pathway)
        regenerate = request.form.get("regenerate")

        if regenerate == "yes" or failed:
            input_data[:,0] -= 1.5
            input_data[:,2] -= 1.5
            df = hybrid_recommendation(input_data, track)
            pathway = build_pathway(df)
            message = "Pathway regenerated based on performance."
        else:
            message = "Progress saved without regeneration."

        # SAVE REPORT (IMPORTANT)
        save_report(selected_id, learner, pathway)

    return render_template(
        "admin.html",
        learner=learner,
        learner_id=selected_id,
        total=len(learner_df),
        pathway=pathway,
        previous_pathway=previous_pathway,
        updated=updated,
        message=message,
        adaptation_reason=adaptation_reason
    )

# =========================
# EXPORT PDF (FIXED)
# =========================
@app.route('/export_pdf/<int:learner_id>')
def export_pdf(learner_id):

    report_path = os.path.join("reports", f"learner_{learner_id}.csv")

    if not os.path.exists(report_path):
        return "No report available. Please submit evaluation first."

    df_report = pd.read_csv(report_path)
    learner = learner_df.iloc[learner_id]

    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet

    pdf_path = os.path.join("reports", f"learner_{learner_id}.pdf")

    doc = SimpleDocTemplate(pdf_path)
    styles = getSampleStyleSheet()
    elements = []

    # HEADER
    elements.append(Paragraph("Adaptive Learning Report", styles['Title']))
    elements.append(Spacer(1, 12))

    elements.append(Paragraph(f"Learner ID: {learner_id}", styles['Normal']))
    elements.append(Paragraph(f"Track: {learner['track']}", styles['Normal']))
    elements.append(Paragraph(f"Attempts: {learner['attempts']}", styles['Normal']))
    elements.append(Paragraph(f"Status: {learner['status']}", styles['Normal']))
    elements.append(Spacer(1, 20))

    # TABLE (REAL DATA)
    data = [["Week", "Module", "Status"]]

    for _, row in df_report.iterrows():
        data.append([row["week"], row["module"], row["status"]])

    table = Table(data)

    table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.grey),
        ('TEXTCOLOR',(0,0),(-1,0),colors.white),
        ('GRID', (0,0), (-1,-1), 1, colors.black),
    ]))

    elements.append(table)

    doc.build(elements)

    return send_file(pdf_path, as_attachment=True)

# =========================
# RUN
# =========================
if __name__ == "__main__":
    app.run(debug=True)