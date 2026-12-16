package com.triagelens.app;

import android.app.DownloadManager;
import android.content.ActivityNotFoundException;
import android.content.BroadcastReceiver;
import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.content.pm.PackageInfo;
import android.database.Cursor;
import android.net.Uri;
import android.os.Build;
import android.os.Environment;
import android.os.Handler;
import android.os.Looper;
import android.provider.Settings;
import android.webkit.JavascriptInterface;
import android.webkit.WebView;
import androidx.core.content.FileProvider;
import java.io.BufferedReader;
import java.io.File;
import java.io.InputStreamReader;
import java.io.FileInputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.Locale;
import org.json.JSONObject;

/**
 * JavaScript interface exposed to the WebView as `window.AndroidAppUpdater`.
 * Handles unknown-sources permission inspection, Settings deep-linking,
 * CORS-free remote manifest fetching, background DownloadManager APK download
 * with redirect/timeout/cleanup safety, and FileProvider package installation.
 */
public class AppUpdateBridge {
    private static final String UPDATE_APK_FILENAME = "triagelens-update.apk";
    private static final long MIN_VALID_APK_BYTES = 1_000_000L;
    private static final long DOWNLOAD_TIMEOUT_MS = 120_000L;
    private static final int MAX_REDIRECTS = 5;

    private final MainActivity activity;
    private final WebView webView;
    private final Handler mainHandler = new Handler(Looper.getMainLooper());

    private BroadcastReceiver activeReceiver = null;
    private long activeDownloadId = -1L;
    private Runnable activeTimeoutRunnable = null;

    public AppUpdateBridge(MainActivity activity, WebView webView) {
        this.activity = activity;
        this.webView = webView;
        cleanupStaleApkFiles();
    }

    public void cleanup() {
        mainHandler.post(this::clearActiveDownloadTracking);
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
            try {
                Intent intent = new Intent(Settings.ACTION_MANAGE_UNKNOWN_APP_SOURCES);
                intent.setData(Uri.parse("package:" + activity.getPackageName()));
                intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
                activity.startActivity(intent);
                return;
            } catch (ActivityNotFoundException ignored) {
                // Fall back to app details on custom OEM ROMs
            }
            try {
                Intent detailsIntent = new Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS);
                detailsIntent.setData(Uri.parse("package:" + activity.getPackageName()));
                detailsIntent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
                activity.startActivity(detailsIntent);
                return;
            } catch (ActivityNotFoundException ignored) {
                // Fall through to security settings
            }
        }
        try {
            Intent intent = new Intent(Settings.ACTION_SECURITY_SETTINGS);
            intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
            activity.startActivity(intent);
        } catch (Exception ignored) {}
    }

    @JavascriptInterface
    public String getAppVersionInfo() {
        try {
            PackageInfo pInfo = activity.getPackageManager().getPackageInfo(activity.getPackageName(), 0);
            long vCode = Build.VERSION.SDK_INT >= Build.VERSION_CODES.P
                ? pInfo.getLongVersionCode()
                : pInfo.versionCode;
            JSONObject obj = new JSONObject();
            obj.put("versionName", pInfo.versionName != null ? pInfo.versionName : "1.2.13");
            obj.put("versionCode", vCode);
            return obj.toString();
        } catch (Exception e) {
            return "{\"versionName\":\"1.2.13\",\"versionCode\":19}";
        }
    }

    /**
     * Fetches the remote version manifest directly in Java to bypass WebView CORS restrictions.
     * Follows up to 5 HTTP/HTTPS redirects (including cross-protocol redirects).
     */
    @JavascriptInterface
    public String fetchRemoteVersionManifest(String manifestUrl) {
        if (manifestUrl == null || (!manifestUrl.startsWith("https://") && !manifestUrl.startsWith("http://"))) {
            return "";
        }

        HttpURLConnection conn = null;
        try {
            String currentUrl = manifestUrl;
            for (int hop = 0; hop <= MAX_REDIRECTS; hop++) {
                URL url = new URL(currentUrl);
                conn = (HttpURLConnection) url.openConnection();
                conn.setRequestMethod("GET");
                conn.setConnectTimeout(8000);
                conn.setReadTimeout(8000);
                conn.setUseCaches(false);
                conn.setInstanceFollowRedirects(false);
                conn.setRequestProperty("Accept", "application/json");
                conn.setRequestProperty("Cache-Control", "no-cache");
                conn.setRequestProperty("User-Agent", "TriageLens-Android");

                int status = conn.getResponseCode();
                if (status == HttpURLConnection.HTTP_MOVED_PERM
                        || status == HttpURLConnection.HTTP_MOVED_TEMP
                        || status == HttpURLConnection.HTTP_SEE_OTHER
                        || status == 307
                        || status == 308) {
                    String location = conn.getHeaderField("Location");
                    conn.disconnect();
                    conn = null;
                    if (location == null || location.trim().isEmpty()) {
                        return "";
                    }
                    URL resolved = new URL(url, location);
                    currentUrl = resolved.toString();
                    continue;
                }

                if (status >= 200 && status < 300) {
                    try (BufferedReader reader = new BufferedReader(
                        new InputStreamReader(conn.getInputStream(), StandardCharsets.UTF_8)
                    )) {
                        StringBuilder sb = new StringBuilder();
                        String line;
                        while ((line = reader.readLine()) != null) {
                            sb.append(line);
                        }
                        return sb.toString();
                    }
                }
                return "";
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
        activity.runOnUiThread(() -> {
            try {
                startDownloadAndInstall(apkUrl, null);
            } catch (Exception e) {
                dispatchJsEvent("onUpdateError", "Failed to start download: " + e.getMessage());
            }
        });
    }

    @JavascriptInterface
    public void downloadAndInstallApkWithHash(final String apkUrl, final String expectedSha256) {
        activity.runOnUiThread(() -> {
            try {
                startDownloadAndInstall(apkUrl, expectedSha256);
            } catch (Exception e) {
                dispatchJsEvent("onUpdateError", "Failed to start download: " + e.getMessage());
            }
        });
    }

    private static String computeFileSha256(File file) throws Exception {
        MessageDigest digest = MessageDigest.getInstance("SHA-256");
        try (FileInputStream in = new FileInputStream(file)) {
            byte[] buffer = new byte[8192];
            int read;
            while ((read = in.read(buffer)) > 0) {
                digest.update(buffer, 0, read);
            }
        }
        byte[] hash = digest.digest();
        StringBuilder sb = new StringBuilder(hash.length * 2);
        for (byte b : hash) {
            sb.append(String.format(Locale.US, "%02x", b & 0xff));
        }
        return sb.toString();
    }

    private void startDownloadAndInstall(String apkUrl, String expectedSha256) {
        if (apkUrl == null || (!apkUrl.startsWith("https://") && !apkUrl.startsWith("http://"))) {
            dispatchJsEvent("onUpdateError", "Invalid APK download URL");
            return;
        }
        final String normalizedHash = expectedSha256 == null ? "" : expectedSha256.trim().toLowerCase(Locale.US);
        // Hash is optional. When a valid 64-character hash is published, verify it before install.
        final String cleanHash = normalizedHash.matches("^[a-f0-9]{64}$") ? normalizedHash : null;

        final Context context = activity.getApplicationContext();
        final DownloadManager manager = (DownloadManager) context.getSystemService(Context.DOWNLOAD_SERVICE);
        if (manager == null) {
            dispatchJsEvent("onUpdateError", "DownloadManager service unavailable");
            return;
        }

        // Cancel any previous in-flight download & receiver before starting a new one
        clearActiveDownloadTracking();
        if (activeDownloadId != -1L) {
            try {
                manager.remove(activeDownloadId);
            } catch (Exception ignored) {}
            activeDownloadId = -1L;
        }

        File downloadsDir = context.getExternalFilesDir(Environment.DIRECTORY_DOWNLOADS);
        if (downloadsDir == null) {
            dispatchJsEvent("onUpdateError", "External downloads storage is unavailable");
            return;
        }
        if (!downloadsDir.exists() && !downloadsDir.mkdirs()) {
            dispatchJsEvent("onUpdateError", "Unable to prepare downloads directory");
            return;
        }

        final File destinationFile = new File(downloadsDir, UPDATE_APK_FILENAME);
        if (destinationFile.exists() && !destinationFile.delete()) {
            // Try removing anyway; DownloadManager will overwrite or pick next name resolved via COLUMN_LOCAL_URI
        }

        Uri uri = Uri.parse(apkUrl);
        DownloadManager.Request request = new DownloadManager.Request(uri);
        request.setTitle("Downloading TriageLens Update");
        request.setDescription("Downloading latest Android APK...");
        request.setNotificationVisibility(DownloadManager.Request.VISIBILITY_VISIBLE_NOTIFY_COMPLETED);
        request.setAllowedOverMetered(true);
        request.setAllowedOverRoaming(true);
        request.setMimeType("application/vnd.android.package-archive");
        request.addRequestHeader("User-Agent", "TriageLens-Android");
        request.addRequestHeader("Accept", "application/vnd.android.package-archive,application/octet-stream,*/*");
        request.setDestinationInExternalFilesDir(context, Environment.DIRECTORY_DOWNLOADS, UPDATE_APK_FILENAME);

        final long downloadId = manager.enqueue(request);
        activeDownloadId = downloadId;
        dispatchJsEvent("onUpdateDownloadStarted", String.valueOf(downloadId));

        IntentFilter filter = new IntentFilter(DownloadManager.ACTION_DOWNLOAD_COMPLETE);
        BroadcastReceiver receiver = new BroadcastReceiver() {
            @Override
            public void onReceive(Context ctx, Intent intent) {
                long id = intent.getLongExtra(DownloadManager.EXTRA_DOWNLOAD_ID, -1L);
                if (id != downloadId) return;

                clearActiveDownloadTracking();
                handleDownloadCompleted(manager, downloadId, destinationFile, cleanHash);
            }
        };

        activeReceiver = receiver;
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            context.registerReceiver(receiver, filter, Context.RECEIVER_EXPORTED);
        } else {
            context.registerReceiver(receiver, filter);
        }

        activeTimeoutRunnable = () -> {
            if (activeDownloadId != downloadId) return;
            clearActiveDownloadTracking();
            try {
                manager.remove(downloadId);
            } catch (Exception ignored) {}
            activeDownloadId = -1L;
            if (destinationFile.exists()) {
                destinationFile.delete();
            }
            dispatchJsEvent("onUpdateError", "Download timed out after 120 seconds. Please check connection and retry.");
        };
        mainHandler.postDelayed(activeTimeoutRunnable, DOWNLOAD_TIMEOUT_MS);
    }

    private void handleDownloadCompleted(DownloadManager manager, long downloadId, File fallbackFile, String expectedSha256) {
        DownloadManager.Query query = new DownloadManager.Query();
        query.setFilterById(downloadId);
        Cursor cursor = null;
        boolean succeeded = false;
        String failReason = "Download failed";
        File downloadedFile = fallbackFile;

        try {
            cursor = manager.query(query);
            if (cursor != null && cursor.moveToFirst()) {
                int statusIdx = cursor.getColumnIndex(DownloadManager.COLUMN_STATUS);
                int reasonIdx = cursor.getColumnIndex(DownloadManager.COLUMN_REASON);
                int localUriIdx = cursor.getColumnIndex(DownloadManager.COLUMN_LOCAL_URI);

                int status = statusIdx >= 0 ? cursor.getInt(statusIdx) : -1;
                if (localUriIdx >= 0) {
                    String localUriStr = cursor.getString(localUriIdx);
                    if (localUriStr != null && localUriStr.startsWith("file://")) {
                        String path = Uri.parse(localUriStr).getPath();
                        if (path != null && !path.isEmpty()) {
                            downloadedFile = new File(path);
                        }
                    }
                }

                if (status == DownloadManager.STATUS_SUCCESSFUL) {
                    succeeded = true;
                } else {
                    int reason = reasonIdx >= 0 ? cursor.getInt(reasonIdx) : -1;
                    failReason = "Download failed (code " + reason + ")";
                }
            } else {
                failReason = "Download cancelled or removed";
            }
        } finally {
            if (cursor != null) {
                cursor.close();
            }
        }

        activeDownloadId = -1L;

        if (!succeeded) {
            if (downloadedFile.exists()) {
                downloadedFile.delete();
            }
            dispatchJsEvent("onUpdateError", failReason);
            return;
        }

        long fileSize = downloadedFile.exists() ? downloadedFile.length() : 0L;
        if (!downloadedFile.exists() || fileSize < MIN_VALID_APK_BYTES || !isValidApkZip(downloadedFile)) {
            if (downloadedFile.exists()) {
                downloadedFile.delete();
            }
            dispatchJsEvent(
                "onUpdateError",
                "Downloaded APK is incomplete or invalid (" + fileSize + " bytes)"
            );
            return;
        }

        // Verify only when a valid hash is published in version.json.
        if (expectedSha256 != null) {
            try {
                String actualHash = computeFileSha256(downloadedFile);
                if (!actualHash.equalsIgnoreCase(expectedSha256)) {
                    downloadedFile.delete();
                    dispatchJsEvent("onUpdateError", "Update verification failed: file hash does not match the published manifest");
                    return;
                }
            } catch (Exception e) {
                downloadedFile.delete();
                dispatchJsEvent("onUpdateError", "Update verification failed: could not compute file hash");
                return;
            }
        }

        dispatchJsEvent("onUpdateDownloadComplete", downloadedFile.getAbsolutePath());
        installApkFile(downloadedFile);
    }

    private void clearActiveDownloadTracking() {
        if (activeTimeoutRunnable != null) {
            mainHandler.removeCallbacks(activeTimeoutRunnable);
            activeTimeoutRunnable = null;
        }
        if (activeReceiver != null) {
            try {
                activity.getApplicationContext().unregisterReceiver(activeReceiver);
            } catch (Exception ignored) {}
            activeReceiver = null;
        }
    }

    private void cleanupStaleApkFiles() {
        try {
            File downloadsDir = activity.getApplicationContext().getExternalFilesDir(Environment.DIRECTORY_DOWNLOADS);
            if (downloadsDir != null && downloadsDir.exists()) {
                File staleApk = new File(downloadsDir, UPDATE_APK_FILENAME);
                if (staleApk.exists()) {
                    staleApk.delete();
                }
            }
        } catch (Exception ignored) {}
    }

    private static boolean isValidApkZip(File file) {
        try (FileInputStream in = new FileInputStream(file)) {
            byte[] header = new byte[4];
            int read = in.read(header);
            return read == 4 && header[0] == 0x50 && header[1] == 0x4B && header[2] == 0x03 && header[3] == 0x04;
        } catch (Exception e) {
            return false;
        }
    }

    private void installApkFile(File apkFile) {
        try {
            if (!apkFile.exists()) {
                dispatchJsEvent("onUpdateError", "APK file missing on disk");
                return;
            }

            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O && !canRequestPackageInstalls()) {
                dispatchJsEvent("onUpdateError", "Unknown sources install permission is required");
                return;
            }

            Intent installIntent = new Intent(Intent.ACTION_VIEW);
            installIntent.setFlags(
                Intent.FLAG_ACTIVITY_NEW_TASK |
                Intent.FLAG_ACTIVITY_CLEAR_TOP |
                Intent.FLAG_GRANT_READ_URI_PERMISSION
            );

            Uri apkUri;
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.N) {
                apkUri = FileProvider.getUriForFile(
                    activity,
                    activity.getPackageName() + ".fileprovider",
                    apkFile
                );
                installIntent.setClipData(android.content.ClipData.newRawUri("", apkUri));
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
        activity.runOnUiThread(() -> {
            if (webView == null) return;
            String quotedDetail = JSONObject.quote(data != null ? data : "");
            String script = "window.dispatchEvent(new CustomEvent("
                + JSONObject.quote(eventName)
                + ", { detail: "
                + quotedDetail
                + " }));";
            webView.evaluateJavascript(script, null);
        });
    }
}
