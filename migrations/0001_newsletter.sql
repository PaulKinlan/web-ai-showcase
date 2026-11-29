-- D1 SQLite schema for Web AI Showcase Weekly Visual Mailing List,
-- Cron Digest, Inbound Ideas Capture, and Admin Dashboard.

CREATE TABLE IF NOT EXISTS subscribers (
  id TEXT PRIMARY KEY,
  email TEXT NOT NULL UNIQUE,
  name TEXT,
  status TEXT NOT NULL DEFAULT 'pending'
    CHECK (status IN ('pending', 'active', 'unsubscribed', 'bounced')),
  confirm_token_hash TEXT,
  unsubscribe_token TEXT NOT NULL UNIQUE,
  source TEXT NOT NULL DEFAULT 'newsletter-page',
  subscribed_at TEXT NOT NULL,
  confirmed_at TEXT,
  unsubscribed_at TEXT,
  unsubscribe_reason TEXT,
  ip_hash TEXT
);

CREATE INDEX IF NOT EXISTS idx_subscribers_status
  ON subscribers(status);

CREATE INDEX IF NOT EXISTS idx_subscribers_subscribed_at
  ON subscribers(subscribed_at);

CREATE INDEX IF NOT EXISTS idx_subscribers_unsubscribed_at
  ON subscribers(unsubscribed_at);

CREATE INDEX IF NOT EXISTS idx_subscribers_confirm_token_hash
  ON subscribers(confirm_token_hash);

CREATE TABLE IF NOT EXISTS newsletter_catalog_items (
  item_key TEXT PRIMARY KEY,
  kind TEXT NOT NULL CHECK (kind IN ('showcase', 'model')),
  slug TEXT NOT NULL,
  title TEXT NOT NULL,
  first_seen_at TEXT NOT NULL,
  first_issue_id TEXT,
  content_hash TEXT NOT NULL,
  last_seen_at TEXT NOT NULL,
  metadata_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_catalog_items_kind_seen
  ON newsletter_catalog_items(kind, first_seen_at DESC);

CREATE TABLE IF NOT EXISTS newsletter_issues (
  id TEXT PRIMARY KEY,
  issue_number INTEGER NOT NULL,
  week_key TEXT NOT NULL,
  subject TEXT NOT NULL,
  status TEXT NOT NULL
    CHECK (status IN ('draft', 'sending', 'sent', 'skipped_no_changes', 'skipped_rate_limit', 'failed')),
  new_showcases_count INTEGER NOT NULL DEFAULT 0,
  new_models_count INTEGER NOT NULL DEFAULT 0,
  updated_count INTEGER NOT NULL DEFAULT 0,
  recipient_count INTEGER NOT NULL DEFAULT 0,
  sent_count INTEGER NOT NULL DEFAULT 0,
  failed_count INTEGER NOT NULL DEFAULT 0,
  html_body TEXT,
  text_body TEXT,
  diff_json TEXT,
  trigger_source TEXT NOT NULL
    CHECK (trigger_source IN ('cron', 'admin_manual', 'admin_test')),
  created_at TEXT NOT NULL,
  sent_at TEXT,
  error_message TEXT
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_issues_sent_week_key
  ON newsletter_issues(week_key)
  WHERE status = 'sent' AND trigger_source = 'cron';

CREATE INDEX IF NOT EXISTS idx_issues_created_at
  ON newsletter_issues(created_at DESC);

CREATE INDEX IF NOT EXISTS idx_issues_status_sent_at
  ON newsletter_issues(status, sent_at DESC);

CREATE TABLE IF NOT EXISTS newsletter_deliveries (
  id TEXT PRIMARY KEY,
  issue_id TEXT NOT NULL REFERENCES newsletter_issues(id) ON DELETE CASCADE,
  subscriber_id TEXT NOT NULL REFERENCES subscribers(id) ON DELETE CASCADE,
  email TEXT NOT NULL,
  status TEXT NOT NULL CHECK (status IN ('sent', 'failed', 'skipped')),
  provider_message_id TEXT,
  error_message TEXT,
  sent_at TEXT NOT NULL,
  UNIQUE(issue_id, subscriber_id)
);

CREATE INDEX IF NOT EXISTS idx_deliveries_issue_id
  ON newsletter_deliveries(issue_id);

CREATE TABLE IF NOT EXISTS demo_ideas (
  id TEXT PRIMARY KEY,
  source TEXT NOT NULL CHECK (source IN ('email', 'web_form')),
  from_email TEXT,
  from_name TEXT,
  to_address TEXT,
  subject TEXT NOT NULL,
  body_text TEXT NOT NULL,
  extracted_urls_json TEXT NOT NULL DEFAULT '[]',
  message_id TEXT,
  status TEXT NOT NULL DEFAULT 'new'
    CHECK (status IN ('new', 'planned', 'built', 'archived')),
  admin_notes TEXT NOT NULL DEFAULT '',
  received_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_demo_ideas_status_received
  ON demo_ideas(status, received_at DESC);

CREATE INDEX IF NOT EXISTS idx_demo_ideas_received_at
  ON demo_ideas(received_at DESC);

CREATE TABLE IF NOT EXISTS rate_limits (
  key TEXT PRIMARY KEY,
  count INTEGER NOT NULL,
  window_start INTEGER NOT NULL
);
