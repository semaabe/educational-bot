# Feature Goals

**Goal:** students ask questions in Discord and get answers from their
professor's course materials, with sources.

These are broad goals, roughly in order. Finished or dropped work goes in
[BACKLOG.md](BACKLOG.md).

## 1. Stable baseline
Upload, ask and get a sourced answer, reliably.
- A fixed set of about 40 real questions, including some it should refuse
- Pilot with one course

## 2. SSO and role-based access (RBAC)
Know who is asking and what they are allowed to do.
- NYU sign-in linked to Discord accounts
- Only professors and TAs manage materials; today any student can
- Students only see their own courses

## 3. Deployment
Run without anyone's laptop.
- A Docker image that builds, checked in CI
- Permanent storage and backups for ChromaDB and Postgres
- Monitoring, and keys kept out of logs

## 4. Better retrieval
Find the right passage more often.
- Keyword search alongside vector search, for names like "Lab 3"
- Page numbers in sources
- A newer embedding model
- Scanned PDFs, slides and other file types

## 5. Agentic retrieval
Let the model search more than once for harder questions.
- Break up questions that span several files or weeks
- Look again when the first results do not answer the question
- Compare against the baseline questions before switching

## 6. Privacy and moderation
Be clear about what is stored and sent to OpenAI.
- Do not save messages that were deleted for profanity; today they are saved
- Rules for how long chat history is kept, and a way to opt out

## 7. Course tools
Build on the baseline once it is trusted.
- Grading help against a rubric
- Channel summaries
- A view for professors of what students ask about most

## 8. Slack
Offer the same bot to courses that use Slack.
- Share the Discord bot's question and upload code instead of copying it
