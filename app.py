import os; os.chdir(os.path.dirname(os.path.abspath(__file__)))
import io, json, secrets
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
import numpy as np, pandas as pd, plotly.express as px
from flask import Flask, render_template, request, session, redirect, abort, flash, Response
from fpdf import FPDF
from sklearn.metrics import roc_curve
from core import db, ml
from core.db import q
app=Flask(__name__); app.secret_key=secrets.token_hex(32); app.config["MAX_CONTENT_LENGTH"]=10*1024*1024
os.makedirs("data",exist_ok=True); db.init()
if not os.path.exists("data/sample_sleep.csv"): ml.synthetic().to_csv("data/sample_sleep.csv",index=False)
NOTE="Educational prototype for early sleep-risk screening using lifestyle patterns and wearable signals. Results are indicative only and are not a medical diagnosis."
IST = ZoneInfo("Asia/Kolkata")

def format_ist(value):
    if not value:
        return ""

    dt = datetime.fromisoformat(
        str(value).replace("Z", "+00:00")
    )

    # Assume SQLite timestamps without timezone are UTC
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)

    return dt.astimezone(IST).strftime(
        "%Y-%m-%d %I:%M:%S %p"
    )
def data(): return pd.read_csv("data/uploaded.csv" if os.path.exists("data/uploaded.csv") else "data/sample_sleep.csv")
def page(view,**k): return render_template("index.html",view=view,NOTE=NOTE,**k)
def charts(figs):
    return [f.update_layout(margin=dict(l=10,r=10,t=45,b=10),paper_bgcolor="rgba(0,0,0,0)").to_html(full_html=False,include_plotlyjs="cdn" if i==0 else False,config={"responsive":True}) for i,f in enumerate(figs)]
@app.before_request
def guard():
    session.setdefault("t",secrets.token_hex(16))
    if request.method=="POST" and request.form.get("t")!=session["t"]: abort(400)
def need(role):
    if session.get("role")!=role: abort(redirect("/login"))
    if role=="user":
        u=q("select * from users where id=? and active=1",session["id"])
        if not u: session.clear(); abort(redirect("/login"))
        return u[0]

# Main role selection page
@app.route("/")
@app.route("/login")
def root():
    if session.get("role") == "admin":
        return redirect("/admin")
    elif session.get("role") == "user":
        return redirect("/dashboard")

    return render_template("role_select.html")


# User Login
@app.route("/user/login", methods=["GET", "POST"])
def user_login():
    if request.method == "POST":
        username = request.form["username"].strip()
        password = request.form["password"]

        user = q(
            "SELECT * FROM users WHERE username=?",
            username
        )

        if user and db.check_pw(password, user[0]["pw"]):
            if user[0].get("active", 1):
                session.update(
                    role="user",
                    id=user[0]["id"]
                )
                return redirect("/dashboard")
            else:
                flash("Your account is disabled.")
        else:
            flash("Invalid username or password.")

    return render_template("auth.html", mode="user_login")


# User Registration
@app.route("/user/register", methods=["GET", "POST"])
def user_register():
    if request.method == "POST":
        name = request.form["name"].strip()
        email = request.form["email"].strip()
        username = request.form["username"].strip()
        password = request.form["password"]

        if not name or "@" not in email:
            flash("Please enter valid name and email.")

        elif len(username) < 3:
            flash("Username must contain at least 3 characters.")

        elif len(password) < 8:
            flash("Password must contain at least 8 characters.")

        elif q("SELECT 1 FROM users WHERE username=?", username):
            flash("Username already exists.")

        else:
            q(
                """INSERT INTO users(username,pw,name,email)
                   VALUES(?,?,?,?)""",
                username,
                db.hash_pw(password),
                name,
                email
            )

            flash("Registration successful! Please login.")
            return redirect("/user/login")

    return render_template("auth.html", mode="user_register")


# Admin Login
@app.route("/admin/login", methods=["GET", "POST"])
def admin_login():
    if request.method == "POST":
        username = request.form["username"].strip()
        password = request.form["password"]

        admin = q(
            "SELECT * FROM admin WHERE username=?",
            username
        )

        if admin and db.check_pw(password, admin[0]["pw"]):
            if admin[0].get("active", 1):
                session.update(
                    role="admin",
                    id=admin[0]["id"]
                )
                return redirect("/admin")
            else:
                flash("Admin account is disabled.")
        else:
            flash("Invalid admin username or password.")

    return render_template("auth.html", mode="admin_login")

@app.route("/logout")
def logout(): session.clear(); return redirect("/login")
def preds(uid): return q("select * from predictions where user_id=? order by id desc",uid)
@app.route("/dashboard")
def dashboard():
    u = need("user")
    rows = preds(u["id"])

    for r in rows:
        r["at_display"] = format_ist(r["at"])

    figs = []

    if rows:
        figs = [
            px.area(
                pd.DataFrame(rows[::-1]),
                x="at",
                y="probability",
                color_discrete_sequence=["#2563eb"],
                title="Model probability of each result"
            )
        ]

    return page(
        "dashboard",
        u=u,
        rows=rows,
        figs=charts(figs)
    )
@app.route("/screen",methods=["GET","POST"])
def screen():
    u=need("user"); art=ml.load(); result=None
    if request.method=="POST" and art:
        try:
            v={}
            for k,(lo,hi,_) in {**ml.LIFE,**ml.WEAR}.items():
                s=request.form.get(k,"").strip(); v[k]=float(s) if s else None
                if v[k] is not None and not lo<=v[k]<=hi: raise ValueError(f"{k} must be between {lo} and {hi}")
            risk,prob=ml.predict(art,v); tips=ml.advice(v)
            pid=q("insert into predictions(user_id,inputs,risk,probability,missing) values(?,?,?,?,?) returning id",u["id"],json.dumps(v),risk,prob,sum(x is None for x in v.values()))[0]["id"]
            for t in tips: q("insert into recommendations(prediction_id,text) values(?,?)",pid,t)
            result=dict(id=pid,risk=risk,prob=prob,tips=tips)
        except ValueError as e: flash(str(e))
    return page("screen",u=u,art=art,result=result,groups=[("Lifestyle",ml.LIFE,False),("Wearable signals (optional)",ml.WEAR,True)],form=request.form)
@app.route("/profile",methods=["GET","POST"])
def profile():
    u=need("user")
    if request.method=="POST":
        q("update users set name=?,email=? where id=?",request.form["name"],request.form["email"],u["id"]); flash("Profile saved"); return redirect("/profile")
    return page("profile",u=u)

@app.route("/report/<int:pid>")
def report(pid):
    u = need("user")

    r = q(
        "SELECT * FROM predictions WHERE id=? AND user_id=?",
        pid, u["id"]
    )

    if not r:
        abort(404)

    r = r[0]

    tips = q(
        "SELECT text FROM recommendations WHERE prediction_id=?",
        pid
    )

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 12, "Sleep-Risk Screening Report", ln=True)

    pdf.set_font("Helvetica", size=12)

    content = [
        f"Name: {u['name']}",
        f"Date: {format_ist(r['at'])}",
        f"Category: {r['risk']}",
        f"Model Probability: {float(r['probability']):.0%}",
        f"Missing Inputs: {r['missing']}",
        "",
        "Recommendations:"
    ]

    content += ["- " + str(t["text"]) for t in tips]
    content += ["", "Important Notice:", NOTE]

    for line in content:
        safe_line = str(line).encode(
            "latin-1", "replace"
        ).decode("latin-1")
        pdf.multi_cell(0, 8, safe_line)

    output = pdf.output(dest="S")

    if isinstance(output, str):
        pdf_bytes = output.encode("latin-1")
    else:
        pdf_bytes = bytes(output)

    return Response(
        pdf_bytes,
        mimetype="application/pdf",
        headers={
            "Content-Disposition":
                f'attachment; filename="Sleep_Report_{pid}.pdf"',
            "Content-Length": str(len(pdf_bytes))
        }
    )

@app.route("/admin")
def admin():
    need("admin"); p=pd.DataFrame(q("select * from predictions")); art=ml.load()
    figs=[px.pie(p,names="risk",hole=.6,title="Risk distribution",color="risk",color_discrete_map={"Low":"#10b981","Moderate":"#f59e0b","High":"#ef4444"})] if len(p) else []
    counts=p.risk.value_counts().to_dict() if len(p) else {}
    cards=[("Users",len(q("select id from users"))),("Predictions",len(p)),*[(l+" risk",counts.get(l,0)) for l in ml.LABELS],("Best model",art["best"] if art else "None")]
    return page("admin",cards=cards,figs=charts(figs))
@app.route("/data",methods=["GET","POST"])
def dataset():
    need("admin")
    if request.method=="POST":
        try:
            f=request.files["file"]; d=pd.read_csv(f)
            miss=set(ml.FEATURES+["risk"])-set(d.columns)
            if miss: raise ValueError(f"missing columns {sorted(miss)}")
            d.to_csv("data/uploaded.csv",index=False); q("insert into datasets(name,rows) values(?,?)",f.filename,len(d)); flash("Dataset uploaded")
        except Exception as e: flash(f"Upload failed: {e}")
        return redirect("/data")
    d=data(); m=d.isna().mean().mul(100).round(1)
    figs=[px.bar(x=m.index,y=m.values,title="Missing values (%)"),px.imshow(d.head(200).isna().astype(int),aspect="auto",title="Missingness heatmap (1 = missing)")]
    return page("data",table=d.head(10).to_html(index=False,classes="t",na_rep="missing"),figs=charts(figs))
@app.route("/models",methods=["GET","POST"])
def models():
    need("admin")
    if request.method=="POST":
        try:
            a=ml.train(data()); q("insert into trainings(best,metrics) values(?,?)",a["best"],json.dumps(a["results"])); flash("Training finished")
        except Exception as e: flash(f"Training failed: {e}")
        return redirect("/models")
    art=ml.load(); table=best=None; figs=[]
    if art:
        res=pd.DataFrame(art["results"]).T.round(3); table=res.to_html(classes="t"); best=art["best"]
        roc=[]
        for i,l in enumerate(ml.LABELS):
            a,b,_=roc_curve(art["y"]==i,art["proba"][:,i]); roc+=[dict(fpr=x,tpr=y,risk=l) for x,y in zip(a,b)]
        pipe=art["model"]; names=[n.replace("missingindicator_","missing: ") for n in pipe["impute"].get_feature_names_out()]
        figs=[px.bar(res[["accuracy","precision","recall","f1","roc_auc"]],barmode="group",title="Model comparison"),
          px.imshow(art["cm"],x=ml.LABELS,y=ml.LABELS,text_auto=True,labels=dict(x="Predicted",y="Actual"),title="Confusion matrix"),
          px.line(pd.DataFrame(roc),x="fpr",y="tpr",color="risk",title="ROC curves"),
          px.bar(x=pipe["model"].feature_importances_,y=names,orientation="h",title="Feature importance"),
          px.line(art["robust"],x="extra_missing",y="f1",color="method",markers=True,title="F1 under extra missing data (%)")]
        
    return page("models",table=table,best=best,figs=charts(figs))
@app.route("/users",methods=["GET","POST"])
def users():
    need("admin")
    if request.method=="POST": q("update users set active=1-active where id=?",request.form["id"]); return redirect("/users")
    s=request.args.get("s","").lower(); st=request.args.get("status","")
    rows=[u for u in q("select id,username,name,email,active,at from users") if s in f"{u['username']} {u['name']} {u['email']}".lower() and st in ("",str(u["active"]))]
    uid=request.args.get("uid",type=int)
    return page("users",users=rows,history=preds(uid) if uid else None)
@app.route("/export/<kind>")
def export(kind):
    need("admin")
    sql={"users":"select id,username,name,email,active,at from users","predictions":"select * from predictions"}.get(kind) or abort(404)
    d=pd.DataFrame(q(sql)).map(lambda v:"'"+v if isinstance(v,str) and v[:1] in "=+-@" else v)
    return Response(d.to_csv(index=False),mimetype="text/csv",headers={"Content-Disposition":f"attachment; filename={kind}.csv"})
if __name__=="__main__": app.run(debug=False)
