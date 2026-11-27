"""Recommends employers that resemble the organizations Dev already targets.

Reads the public jobs-feed data (orgs.csv, data/jobs.json) from a checkout given by JOBS_FEED (default ./jobs-feed),
keeps a running profile of every employer's postings in data/profiles.json, and writes ranked suggestions to
data/suggestions.json and data/suggestions.md.
"""
