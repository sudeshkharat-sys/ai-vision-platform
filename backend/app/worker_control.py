"""A small hook between the exe launcher and the web API.

The exe launcher owns the Celery worker process. When it starts, it puts a
function here that restarts the worker. The web API (api/jobs.py) calls it
when you press "Restart worker". When the backend runs any other way
(Docker, plain dev), nobody sets it and the API says it is not available.
"""

restart_worker = None   # set by deploy/exe/launcher.py: a function with no arguments
