import os

from itsdangerous import (
    URLSafeTimedSerializer,
    BadSignature,
    SignatureExpired
)
from fastapi import HTTPException, Depends
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials


# DEMO USERS — replace with a secure database before deployment.
USERS = {
    "admin": {
        "password": "Admin@123",
        "role": "admin"
    },
    "employee": {
        "password": "Employee@123",
        "role": "employee"
    }
}

SECRET_KEY = os.getenv(
    "AUTH_SECRET",
    "change-this-demo-secret-before-deployment"
)

serializer = URLSafeTimedSerializer(SECRET_KEY)

security = HTTPBearer()


def login_user(username: str, password: str):
    user = USERS.get(username)

    if not user or user["password"] != password:
        raise HTTPException(
            status_code=401,
            detail="Invalid username or password"
        )

    token = serializer.dumps({
        "username": username,
        "role": user["role"]
    })

    return {
        "access_token": token,
        "token_type": "bearer",
        "role": user["role"]
    }


def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security)
):
    try:
        data = serializer.loads(
            credentials.credentials,
            max_age=3600
        )

        return data

    except SignatureExpired:
        raise HTTPException(
            status_code=401,
            detail="Session expired. Please log in again."
        )

    except BadSignature:
        raise HTTPException(
            status_code=401,
            detail="Invalid authentication token."
        )


def require_admin(user=Depends(get_current_user)):
    if user.get("role") != "admin":
        raise HTTPException(
            status_code=403,
            detail="Administrator access required."
        )

    return user