import requests

url = "http://127.0.0.1:8000/predict"

files = {
    "file": open("helmet.jpg", "rb")
}

response = requests.post(url, files=files)

print(response.json())