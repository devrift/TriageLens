package com.triagelens.app;

import android.app.DownloadManager;
import android.content.BroadcastReceiver;
import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.content.pm.PackageInfo;
import android.database.Cursor;
import android.net.Uri;
import android.os.Build;
import android.os.Environment;
import android.provider.Settings;
import android.webkit.JavascriptInterface;
import android.webkit.WebView;
import androidx.core.content.FileProvider;
import java.io.BufferedReader;
import java.io.File;
import java.io.InputStreamReader;
import java.net.HttpURLConnection;
import java.net.URL;

/**
 * JavaScript interface exposed to the WebView as `window.AndroidAppUpdater`.
 * Handles unknown-sources permission inspection, Settings deep-linking,
 * CORS-free remote manifest fetching, background DownloadManager APK download,
 * DownloadManager status validation, and FileProvider package installation.
 */
public class AppUpdateBridge {
    private static final String UPDATE_APK_FILENAME = "triagelens-update.apk";
    private final MainActivity activity;
    private final WebView webView;

    public AppUpdateBridge(MainActivity activity, WebView webView) {
        this.activity = activity;
        this.webView = webView;
    }

    @JavascriptInterface
    public boolean canRequestPackageInstalls() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            return activity.getPackageManager().canRequestPackageInstalls();
        }
        return true;
    }

    @JavascriptInterface
    public void openUnknownSourcesSettings() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            Intent intent = new Intent(Settings.ACTION_MANAGE_UNKNOWN_APP_SOURCES);
            intent.setData(Uri.parse("package:" + activity.getPackageName()));
            intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
            activity.startActivity(intent);
        } else {
            Intent intent = new Intent(Settings.ACTION_SECURITY_SETTINGS);
            intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
            activity.startActivity(intent);
        }
    }

    @JavascriptInterface
    public String getAppVersionInfo() {
        try {
            PackageInfo pInfo = activity.getPackageManager().getPackageInfo(activity.getPackageName(), 0);
            long vCode = Build.VERSION.SDK_INT >= Build.VERSION_CODES.P
                ? pInfo.getLongVersionCode()
                : pInfo.versionCode;
            return "{\"versionName\":\"" + pInfo.versionName + "\",\"versionCode\":" + vCode + "}";
        } catch (Exception e) {
            return "{\"versionName\":\"1.1.0\",\"versionCode\":3}";
        }
    }

    /**
     * Fetches the remote version manifest directly in Java to bypass WebView CORS restrictions.
     * Called synchronously from JS background promise or fallback.
     */
    @JavascriptInterface
    public String fetchRemoteVersionManifest(String manifestUrl) {
        HttpURLConnection conn = null;
        try {
            URL url = new URL(manifestUrl);
            conn = (HttpURLConnection) url.openConnection();
            conn.setRequestMethod("GET");
            conn.setConnectTimeout(8000);
            conn.setReadTimeout(8000);
            conn.setUseCaches(false);
            conn.setInstanceFollowRedirects(true);
            conn.setRequestProperty("Accept", "application/json");
            conn.setRequestProperty("Cache-Control", "no-cache");

            int status = conn.getResponseCode();
            if (status >= 200 && status < 300) {
                BufferedReader reader = new BufferedReader(new InputStreamReader(conn.getInputStream()));
                StringBuilder sb = new StringBuilder();
                String line;
                while ((line = reader.readLine()) != null) {
                    sb.append(line);
                }
                reader.close();
                return sb.toString();
            }
            return "";
        } catch (Exception e) {
            return "";
        } finally {
            if (conn != null) {
                conn.disconnect();
            }
        }
    }

    @JavascriptInterface
    public void downloadAndInstallApk(final String apkUrl) {
        activity.runOnUiThread(new Runnable() {
            @Override
            public void run() {
                try {
                    startDownloadAndInstall(apkUrl);
                } catch (Exception e) {
                    dispatchJsEvent("onUpdateError", "Failed to start download: " + e.getMessage());
                }
            }
        });
    }

    private void startDownloadAndInstall(String apkUrl) {
        final Context context = activity.getApplicationContext();
        Uri uri = Uri.parse(apkUrl);

        File downloadsDir = context.getExternalFilesDir(Environment.DIRECTORY_DOWNLOADS);
        if (downloadsDir == null) {
            downloadsDir = context.getCacheDir();
        }
        final File destinationFile = new File(downloadsDir, UPDATE_APK_FILENAME);
        if (destinationFile.exists()) {
            destinationFile.delete();
        }

        DownloadManager.Request request = new DownloadManager.Request(uri);
        request.setTitle("Downloading TriageLens Update");
        request.setDescription("Downloading latest Android APK...");
        request.setNotificationVisibility(DownloadManager.Request.VISIBILITY_VISIBLE_NOTIFY_COMPLETED);
        request.setAllowedOverMetered(true);
        request.setAllowedOverRoaming(true);
        request.setMimeType("application/vnd.android.package-archive");
        request.setDestinationInExternalFilesDir(context, Environment.DIRECTORY_DOWNLOADS, UPDATE_APK_FILENAME);

        final DownloadManager manager = (DownloadManager) context.getSystemService(Context.DOWNLOAD_SERVICE);
        if (manager == null) {
            dispatchJsEvent("onUpdateError", "DownloadManager service unavailable");
            return;
        }

        final long downloadId = manager.enqueue(request);
        dispatchJsEvent("onUpdateDownloadStarted", String.valueOf(downloadId));

        IntentFilter filter = new IntentFilter(DownloadManager.ACTION_DOWNLOAD_COMPLETE);
        BroadcastReceiver receiver = new BroadcastReceiver() {
            @Override
            public void onReceive(Context ctx, Intent intent) {
                long id = intent.getLongExtra(DownloadManager.EXTRA_DOWNLOAD_ID, -1);
                if (id != downloadId) return;

                try {
                    ctx.unregisterReceiver(this);
                } catch (Exception ignored) {}

                DownloadManager.Query query = new DownloadManager.Query();
                query.setFilterById(downloadId);
                Cursor cursor = null;
                boolean succeeded = false;
                String failReason = "Download failed";

                try {
                    cursor = manager.query(query);
                    if (cursor != null && cursor.moveToFirst()) {
                        int statusIdx = cursor.getColumnIndex(DownloadManager.COLUMN_STATUS);
                        int reasonIdx = cursor.getColumnIndex(DownloadManager.COLUMN_REASON);
                        int status = statusIdx >= 0 ? cursor.getInt(statusIdx) : -1;
                        if (status == DownloadManager.STATUS_SUCCESSFUL) {
                            succeeded = true;
                        } else {
                            int reason = reasonIdx >= 0 ? cursor.getInt(reasonIdx) : -1;
                            failReason = "Download failed (code " + reason + ")";
                        }
                    }
                } finally {
                    if (cursor != null) {
                        cursor.close();
                    }
                }

                if (!succeeded || !destinationFile.exists() || destinationFile.length() < 1000000L) {
                    dispatchJsEvent("onUpdateError", failReason);
                    return;
                }

                dispatchJsEvent("onUpdateDownloadComplete", destinationFile.getAbsolutePath());
                installApkFile(destinationFile);
            }
        };

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            context.registerReceiver(receiver, filter, Context.RECEIVER_EXPORTED);
        } else {
            context.registerReceiver(receiver, filter);
        }
    }

    private void installApkFile(File apkFile) {
        try {
            if (!apkFile.exists()) {
                dispatchJsEvent("onUpdateError", "APK file missing on disk");
                return;
            }

            Intent installIntent = new Intent(Intent.ACTION_VIEW);
            installIntent.setFlags(Intent.FLAG_ACTIVITY_NEW_TASK | Intent.FLAG_GRANT_READ_URI_PERMISSION);

            Uri apkUri;
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.N) {
                apkUri = FileProvider.getUriForFile(
                    activity,
                    activity.getPackageName() + ".fileprovider",
                    apkFile
                );
            } else {
                apkUri = Uri.fromFile(apkFile);
            }

            installIntent.setDataAndType(apkUri, "application/vnd.android.package-archive");
            activity.startActivity(installIntent);
            dispatchJsEvent("onUpdateInstallerLaunched", "Success");
        } catch (Exception e) {
            dispatchJsEvent("onUpdateError", "Failed to launch installer: " + e.getMessage());
        }
    }

    private void dispatchJsEvent(final String eventName, final String data) {
        activity.runOnUiThread(new Runnable() {
            @Override
            public void run() {
                String safeData = data.replace("\"", "\\\"");
                String script = "window.dispatchEvent(new CustomEvent('" + eventName + "', { detail: \"" + safeData + "\" }));";
                webView.evaluateJavascript(script, null);
            }
        });
    }
}
