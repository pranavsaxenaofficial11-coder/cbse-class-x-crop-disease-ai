=====================================================================
 AGRIVISION AI - USB TRANSFER & SECONDARY MACHINE (MACHINE B) GUIDE
=====================================================================

Welcome! This USB drive contains the complete AgriVision AI production
repository, trained models, datasets, and automation scripts.

---------------------------------------------------------------------
QUICK START ON MACHINE B:
---------------------------------------------------------------------
1. Copy the 'agri-vision-ai' folder from this USB drive onto your laptop
   (e.g., C:\Users\<YourName>\agri-vision-ai).

2. Double-click:
   setup_machine_b.bat
   (This creates the local Python virtual environment and installs all dependencies).

3. To connect to Machine A (or Render) and run continuous training:
   Double-click:
   scripts\run_machine_b.bat

   Choose:
   [1] Continuous Sync & Retraining (Fetches verified farmer photos from website)
   [2] Full Dataset Retraining from Scratch (20 GB RAM + 100% Unfrozen Model)
   [3] Weekly Automated Cleanup (Deduplication & 7-day stale purge)

---------------------------------------------------------------------
CONNECTING TO THE LIVE WEBSITE FROM MACHINE B:
---------------------------------------------------------------------
Make sure both laptops are on the same Wi-Fi network.
Open your browser on Machine B and navigate to:
   http://192.168.0.109:8000
(Or your cloud Render URL).

Admin Inspection Dashboard:
   http://192.168.0.109:8000/api/admin/users
=====================================================================
