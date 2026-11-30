---
title: Support Ticket Router
emoji: 🚲
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.31.0
python_version: "3.12"
app_file: app.py
pinned: false
short_description: Suggests the queue for a bike-share support message
---

# Support ticket router

Type a Lakeshore Bike Share support message and get a score for each queue:
billing, bike_fault, station and account. The model is a DistilBERT fine-tuned
on 300 invented messages, as a course exercise.
