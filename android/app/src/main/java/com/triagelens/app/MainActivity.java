package com.triagelens.app;

import android.Manifest;
import android.content.pm.PackageManager;
import android.os.Bundle;
import android.webkit.PermissionRequest;
import android.webkit.WebView;
import androidx.core.app.ActivityCompat;
import androidx.core.content.ContextCompat;
import com.getcapacitor.BridgeActivity;
import com.getcapacitor.BridgeWebChromeClient;

public class MainActivity extends BridgeActivity {
    private static final int CAMERA_PERMISSION_REQUEST = 1001;
    private boolean bridgeConfigured = false;

    @Override
    public void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        configureWebViewBridge();

        // Request Android OS CAMERA permission at launch
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            ActivityCompat.requestPermissions(this, new String[]{Manifest.permission.CAMERA}, CAMERA_PERMISSION_REQUEST);
        }
    }

    @Override
    public void onStart() {
        super.onStart();
        configureWebViewBridge();
    }

    private void configureWebViewBridge() {
        if (bridgeConfigured || this.bridge == null || this.bridge.getWebView() == null) {
            return;
        }

        final WebView webView = this.bridge.getWebView();
        webView.addJavascriptInterface(new AppUpdateBridge(this, webView), "AndroidAppUpdater");

        // Subclass Capacitor's BridgeWebChromeClient instead of overwriting with raw WebChromeClient
        webView.setWebChromeClient(new BridgeWebChromeClient(this.bridge) {
            @Override
            public void onPermissionRequest(final PermissionRequest request) {
                boolean cameraGranted = ContextCompat.checkSelfPermission(
                    MainActivity.this,
                    Manifest.permission.CAMERA
                ) == PackageManager.PERMISSION_GRANTED;

                if (cameraGranted) {
                    runOnUiThread(new Runnable() {
                        @Override
                        public void run() {
                            request.grant(request.getResources());
                        }
                    });
                } else {
                    super.onPermissionRequest(request);
                }
            }
        });

        bridgeConfigured = true;
    }
}
