import sqlite3, hashlib, secrets, hmac
DB="data/app.db"
def q(sql,*a):
    c=sqlite3.connect(DB); c.row_factory=sqlite3.Row
    with c: cur=c.execute(sql,a); rows=[dict(r) for r in cur.fetchall()]
    c.close(); return rows
def hash_pw(p,salt=None):
    salt=salt or secrets.token_hex(16)
    return salt+"$"+hashlib.pbkdf2_hmac("sha256",p.encode(),salt.encode(),200000).hex()
def check_pw(p,h): return hmac.compare_digest(hash_pw(p,h.split("$")[0]),h)
def init():
    for t in ["users(id integer primary key,username text unique,pw text,name text,email text,active int default 1",
      "admin(id integer primary key,username text unique,pw text",
      "datasets(id integer primary key,name text,rows int",
      "trainings(id integer primary key,best text,metrics text",
      "predictions(id integer primary key,user_id int,inputs text,risk text,probability real,missing int",
      "recommendations(id integer primary key,prediction_id int,text text"]:
        q(f"create table if not exists {t},at text default current_timestamp)")
    if not q("select 1 from admin"): q("insert into admin(username,pw) values(?,?)","admin",hash_pw("Admin@123"))
