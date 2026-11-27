"""Production auth for the v2 application; starter demo auth remains untouched."""
import os,hmac
from itsdangerous import URLSafeTimedSerializer,BadSignature,SignatureExpired
from fastapi import HTTPException,Depends
from fastapi.security import HTTPBearer,HTTPAuthorizationCredentials
if os.getenv("APP_ENV","development").lower()=="production":
    USERS={"admin":{"password":os.environ["ADMIN_PASSWORD"],"role":"admin"},
           "employee":{"password":os.environ["EMPLOYEE_PASSWORD"],"role":"employee"}}
else:
    USERS={"admin":{"password":os.getenv("ADMIN_PASSWORD","Admin@123"),"role":"admin"},
           "employee":{"password":os.getenv("EMPLOYEE_PASSWORD","Employee@123"),"role":"employee"}}
SECRET_KEY=os.getenv("AUTH_SECRET","development-only-change-me-before-deployment")
serializer=URLSafeTimedSerializer(SECRET_KEY)
security=HTTPBearer()
def login_user(username,password):
    user=USERS.get(username)
    if not user or not hmac.compare_digest(user["password"],password):
        raise HTTPException(status_code=401,detail="Invalid username or password")
    return {"access_token":serializer.dumps({"username":username,"role":user["role"]}),"token_type":"bearer","role":user["role"]}
def get_current_user(credentials:HTTPAuthorizationCredentials=Depends(security)):
    try:return serializer.loads(credentials.credentials,max_age=3600)
    except SignatureExpired:raise HTTPException(status_code=401,detail="Session expired.")
    except BadSignature:raise HTTPException(status_code=401,detail="Invalid authentication token.")
def require_admin(user=Depends(get_current_user)):
    if user.get("role")!="admin":raise HTTPException(status_code=403,detail="Administrator access required.")
    return user
