import requests

base_url = "http://127.0.0.1:8001"

print("Registering user...")
res = requests.post(f"{base_url}/api/auth/register", json={
    "fullName": "Test User",
    "email": "test2@example.com",
    "password": "password123"
})
print("Register:", res.status_code, res.text)

print("Logging in...")
res = requests.post(f"{base_url}/api/auth/login", json={
    "email": "test2@example.com",
    "password": "password123"
})
print("Login:", res.status_code, res.text)

if res.ok:
    token = res.json().get("access_token")
    print("Calling chat endpoint...")
    res = requests.post(f"{base_url}/api/chat/ask", json={
        "question": "hi"
    }, headers={"Authorization": f"Bearer {token}"})
    print("Chat:", res.status_code, res.text)
