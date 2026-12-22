import firebase_admin
from firebase_admin import credentials, auth

cred = credentials.Certificate("/etc/secrets/greensense-cf89f-firebase-adminsdk-fbsvc-7ca808f681.json")
firebase_admin.initialize_app(cred)
