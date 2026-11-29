# Newsletter, Inbound Ideas & `/admin/` Cloudflare Setup

The code in this repository implements the Weekly Visual Mailing List, weekly cron digest,
inbound `ideas@webai.show` / `unsubscribe@webai.show` email handler, and protected `/admin/`
operations dashboard with zero external dependencies.

Before deploying live email sending and D1 persistence on `webai.show`, the integrator runs
these provisioning steps once against Cloudflare:

## 1. Create the D1 Database & Apply Schema

```bash
npx wrangler d1 create webai-newsletter
```

Copy the returned `database_id` into `wrangler.jsonc` by uncommenting the `d1_databases` block:

```jsonc
  "d1_databases": [
    {
      "binding": "DB",
      "database_name": "webai-newsletter",
      "database_id": "<your-d1-database-id>"
    }
  ],
```

Apply the migration to remote D1 (and `--local` for `wrangler dev`):

```bash
npx wrangler d1 migrations apply webai-newsletter --remote
```

## 2. Enable Cloudflare Email Service & Inbound Email Routing

1. In the Cloudflare Dashboard for `webai.show`:
   - **Email Service (Sending):** Enable Email Sending for `webai.show` (DNS SPF/DKIM/DMARC records are added automatically), then uncomment the `send_email` block in `wrangler.jsonc`:
     ```jsonc
     "send_email": [
       {
         "name": "EMAIL"
       }
     ],
     ```
   - **Email Routing (Inbound):** Enable Email Routing on `webai.show` and route:
     - `ideas@webai.show` → Worker `web-ai-showcase`
     - `paul@webai.show` → Worker `web-ai-showcase`
     - `unsubscribe@webai.show` → Worker `web-ai-showcase`
   - Verify `paul.kinlan@gmail.com` as a destination address in Cloudflare Email Routing so `message.forward("paul.kinlan@gmail.com")` succeeds.

## 3. Configure Secrets & Protect `/admin/` with Cloudflare Access

Set a cryptographic HMAC/IP-salting secret:

```bash
npx wrangler secret put NEWSLETTER_SECRET
```

Protect `/admin` and `/api/admin` in **Cloudflare Zero Trust → Access → Applications**:
1. Create a Self-Hosted application covering:
   - `webai.show/admin`
   - `webai.show/admin/*`
   - `webai.show/api/admin/*`
2. Restrict the policy to `paul.kinlan@gmail.com`.
3. Add the Access Application Audience (`AUD`) tag and team domain to `wrangler.jsonc` `vars` (or as secrets):
   - `CF_ACCESS_TEAM_DOMAIN` (e.g. `yourteam.cloudflareaccess.com`)
   - `CF_ACCESS_AUD` (the Application Audience tag)

For local `wrangler dev` or CLI testing without Cloudflare Access, optionally set `ADMIN_API_TOKEN`
via `.dev.vars` or `wrangler secret put ADMIN_API_TOKEN` (keep unset in production when Access is active).

## 4. Deploy & Seed Initial Catalog Baseline

```bash
npx wrangler deploy
```

Once deployed, open `https://webai.show/admin/` and click **Seed Catalog Baseline** (or let the first
Monday `09:00 UTC` cron run seed it automatically) so only genuinely new showcases and models added
after launch appear in Issue #1.
