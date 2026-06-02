import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from tkinter import *

data = pd.read_csv(
    "spam.csv",
    sep="\t",
    names=["label", "message"]
)

x = data["message"]
y = data["label"]

cv = CountVectorizer()
x = cv.fit_transform(x)

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42
)

model = MultinomialNB()
model.fit(x_train, y_train)

def check_message():
    message = entry.get("1.0", END).strip()

    if not message:
        result.config(text="Please enter a message!")
        return

    message_data = cv.transform([message])
    prediction = model.predict(message_data)

    if prediction[0] == "spam":
        result.config(text="❌ SPAM MESSAGE")
    else:
        result.config(text="✅ NOT SPAM")

root = Tk()
root.title("AI Spam Email Classifier")
root.geometry("800x600")
root.configure(bg="#141414")
root.resizable(False, False)

title = Label(
    root,
    text="📧 AI Spam Email Classifier",
    font=("Arial", 22, "bold"),
    bg="#141414",
    fg="white"
)
title.pack(pady=20)

Label(
    root,
    text="Enter Email / SMS Message",
    font=("Arial", 14, "bold"),
    bg="#141414",
    fg="white"
).pack(pady=10)

entry = Text(
    root,
    height=8,
    width=60,
    font=("Arial", 12)
)
entry.pack(pady=10)

Button(
    root,
    text="Check Message",
    font=("Arial", 12, "bold"),
    bg="red",
    fg="white",
    padx=15,
    pady=8,
    command=check_message
).pack(pady=15)

result = Label(
    root,
    text="",
    font=("Arial", 18, "bold"),
    bg="#141414",
    fg="white"
)
result.pack(pady=20)

footer = Label(
    root,
    text="Developed by Tauzeeh Tanzeel | AI Internship Project",
    font=("Arial", 10),
    bg="#141414",
    fg="lightgray"
)
footer.pack(side="bottom", pady=15)

root.mainloop()