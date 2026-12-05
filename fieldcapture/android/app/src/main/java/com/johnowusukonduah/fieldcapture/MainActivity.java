package com.johnowusukonduah.fieldcapture;

import android.Manifest;
import android.annotation.SuppressLint;
import android.content.ContentResolver;
import android.content.ContentValues;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.graphics.Color;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Environment;
import android.os.Handler;
import android.os.Looper;
import android.provider.MediaStore;
import android.text.TextUtils;
import android.view.Gravity;
import android.view.View;
import android.webkit.DownloadListener;
import android.webkit.MimeTypeMap;
import android.webkit.ValueCallback;
import android.webkit.WebChromeClient;
import android.webkit.WebResourceError;
import android.webkit.WebResourceRequest;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.FrameLayout;
import android.widget.ProgressBar;
import android.widget.TextView;
import android.widget.Toast;

import androidx.appcompat.app.AppCompatActivity;
import androidx.core.app.ActivityCompat;
import androidx.core.content.ContextCompat;

import com.chaquo.python.PyObject;
import com.chaquo.python.Python;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.InetSocketAddress;
import java.net.Socket;
import java.net.URL;
import java.net.URLDecoder;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * The entire native side of this app: start the Python backend (the SAME Flask app webapp/app.py
 * defines -- nothing reimplemented here), wait until it is actually accepting connections, THEN
 * point a WebView at it. Adapted from the betpredictor project's own MainActivity (same author,
 * same proven pattern for the same problem) -- that project's optional scraper WebView bridge is
 * not carried over, since FieldCapture has nothing equivalent to scrape.
 *
 * Things this class does so that a busy or failed page is never mistaken for a dead app:
 *
 *  - the Python backend is started on a background thread, not the UI thread (importing Flask
 *    and this app's engine takes a moment on a phone and would otherwise freeze the screen);
 *  - a page that is still loading shows a progress bar, and after a few seconds a plain "still
 *    working" line;
 *  - when a page fails to load, THAT page is retried (not the home page -- a slow or failed tap
 *    deep in the app, e.g. mid-interval-entry, must not silently drop the geologist back to the
 *    pit list);
 *  - the backend reports why it could not start (server_boot.last_error()) and that reason is shown;
 *  - the WebView never uses its cache for this local app, and links and redirects stay inside the app;
 *  - EVERY download link in this app (a Content-Disposition: attachment response from any
 *    webapp/app.py route -- the Export page's own files, and every Geospatial MRE report/
 *    shapefile download) is handled by ExportDownloadListener below, which re-fetches the exact
 *    URL the WebView resolved (our own loopback server) and streams the response into the
 *    device's public Downloads folder. This never assumes WHERE webapp/app.py chose to write
 *    the file on disk -- different routes use different directories -- so it works uniformly
 *    for every current and future download route, not just /export/download/<filename>.
 *
 * Not yet verified on a real device (see docs/ANDROID_APP.md): no Android SDK, emulator or device
 * is available in the sandbox this was written in, so everything above is written to the documented,
 * standard Android APIs for each case (WebView/DownloadListener, a plain HttpURLConnection GET
 * against our own loopback server, MediaStore.Downloads on API 29+, legacy external storage + a
 * runtime permission request below that), not run and watched work.
 */
public class MainActivity extends AppCompatActivity {
    private static final int MAX_WAIT_MS = 90_000;   // first launch on a slow phone loads Python and the whole engine
    private static final int POLL_INTERVAL_MS = 150;
    private static final int MAX_LOAD_RETRIES = 3;
    private static final int RETRY_DELAY_MS = 1_500;
    private static final int SLOW_HINT_MS = 6_000;
    private static final int WRITE_STORAGE_PERMISSION_REQUEST = 1001;
    private static final int FILE_CHOOSER_REQUEST = 1002;

    private final Handler main = new Handler(Looper.getMainLooper());
    private WebView webView;
    private ProgressBar progressBar;
    private TextView slowHint;
    private PyObject serverBoot;
    private int port = -1;
    private int loadRetries = 0;
    private boolean showingProblem = false;
    // Set only while the system file-picker launched by onShowFileChooser below is on screen --
    // this IS the "Choose File" button's own click handler, from the WebView's point of view: a
    // plain WebView never shows ANY file-chooser UI for an <input type="file"> on its own (a
    // well-documented, long-standing Android WebView gap, not a bug in this app's own HTML/JS --
    // the GIS Maps and Geological Repository upload forms' file inputs are perfectly ordinary),
    // so without this field and the override/onActivityResult pair below, tapping that input
    // does precisely nothing, which is exactly the reported symptom.
    private ValueCallback<Uri[]> pendingFileChooserCallback = null;
    private String lastRequestedUrl = null;
    // Set only on Android 9 (API 28) and below, while a download is waiting on the
    // WRITE_EXTERNAL_STORAGE permission request below -- retried once the user answers it,
    // then cleared either way. Never set on Android 10+, which never requests this permission.
    private PendingDownload pendingDownload = null;
    private static final Pattern CONTENT_DISPOSITION_FILENAME = Pattern.compile("filename=\"?([^\";]+)\"?");

    private static final class PendingDownload {
        final String url;
        final String filename;
        final String mimeType;

        PendingDownload(String url, String filename, String mimeType) {
            this.url = url;
            this.filename = filename;
            this.mimeType = mimeType;
        }
    }
    private final Runnable showSlowHint = () -> {
        if (slowHint != null && progressBar != null && progressBar.getVisibility() == View.VISIBLE) {
            slowHint.setVisibility(View.VISIBLE);
        }
    };

    @SuppressLint("SetJavaScriptEnabled")
    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        FrameLayout root = new FrameLayout(this);
        webView = new WebView(this);
        WebSettings settings = webView.getSettings();
        settings.setJavaScriptEnabled(true);
        settings.setDomStorageEnabled(true);
        // Every page is generated by the local server and changes with the data: never answer from the cache.
        settings.setCacheMode(WebSettings.LOAD_NO_CACHE);
        webView.setWebViewClient(new AppClient());
        webView.setDownloadListener(new ExportDownloadListener());
        webView.setWebChromeClient(new WebChromeClient() {
            @Override
            public void onProgressChanged(WebView view, int newProgress) {
                if (newProgress >= 100) {
                    progressBar.setVisibility(View.GONE);
                    slowHint.setVisibility(View.GONE);
                    main.removeCallbacks(showSlowHint);
                } else {
                    progressBar.setProgress(newProgress);
                    if (progressBar.getVisibility() != View.VISIBLE) {
                        progressBar.setVisibility(View.VISIBLE);
                        main.removeCallbacks(showSlowHint);
                        main.postDelayed(showSlowHint, SLOW_HINT_MS);
                    }
                }
            }

            /** Without this override, a WebView's default behaviour for
             * an <input type="file"> click is to do nothing at all --
             * no system picker, no error, no sign anything was tapped.
             * `fileChooserParams.createIntent()` builds the right
             * ACTION_GET_CONTENT/ACTION_OPEN_DOCUMENT intent already,
             * respecting the HTML's own `accept` attribute (the GIS
             * Maps and Geological Repository upload forms set
             * accept=".zip,.tif,.tiff") and its `multiple` attribute,
             * so this never needs to special-case which upload form
             * triggered it. */
            @Override
            public boolean onShowFileChooser(
                    WebView view, ValueCallback<Uri[]> filePathCallback, FileChooserParams fileChooserParams) {
                if (pendingFileChooserCallback != null) {
                    // A second chooser request arrived before the first was answered -- tell the
                    // WebView the first one got nothing, rather than silently dropping it and
                    // leaking its callback.
                    pendingFileChooserCallback.onReceiveValue(null);
                    pendingFileChooserCallback = null;
                }
                pendingFileChooserCallback = filePathCallback;
                Intent intent;
                try {
                    intent = fileChooserParams.createIntent();
                } catch (Exception e) {
                    pendingFileChooserCallback = null;
                    return false;
                }
                try {
                    startActivityForResult(Intent.createChooser(intent, "Choose a file"), FILE_CHOOSER_REQUEST);
                } catch (android.content.ActivityNotFoundException e) {
                    Toast.makeText(MainActivity.this, "No file picker app is available on this device.", Toast.LENGTH_LONG).show();
                    pendingFileChooserCallback = null;
                    return false;
                }
                return true;
            }
        });
        root.addView(webView, new FrameLayout.LayoutParams(FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT));

        progressBar = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
        progressBar.setMax(100);
        progressBar.setVisibility(View.GONE);
        root.addView(progressBar, new FrameLayout.LayoutParams(FrameLayout.LayoutParams.MATCH_PARENT, 8, Gravity.TOP));

        slowHint = new TextView(this);
        slowHint.setText("Still working -- the first launch after installing does one-off set-up and can take a little while. Please wait; the page will appear by itself.");
        slowHint.setTextSize(13f);
        slowHint.setTextColor(Color.WHITE);
        slowHint.setBackgroundColor(Color.parseColor("#CC2A6F4F"));
        slowHint.setPadding(24, 16, 24, 16);
        slowHint.setVisibility(View.GONE);
        root.addView(slowHint, new FrameLayout.LayoutParams(FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.WRAP_CONTENT, Gravity.BOTTOM));
        setContentView(root);

        // Starting the backend imports Flask and this app's whole engine: do it off the UI thread so the screen stays responsive.
        final String dataDir = getFilesDir().getAbsolutePath();
        new Thread(() -> {
            try {
                serverBoot = Python.getInstance().getModule("server_boot");
                // Idempotent on the Python side -- safe to call again if this Activity is re-created.
                port = serverBoot.callAttr("start", dataDir).toInt();
            } catch (Throwable t) {
                main.post(() -> showProblem("The Python backend could not be loaded.", String.valueOf(t)));
                return;
            }
            if (port < 0) {
                main.post(() -> showProblem("The backend could not start.", pythonError()));
                return;
            }
            waitForServerThenLoad(System.currentTimeMillis(), null);
        }, "backend-start").start();
    }

    private final class AppClient extends WebViewClient {
        @Override
        public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest request) {
            // Stay inside the app for our own server; nothing else is ever opened from here.
            return !"127.0.0.1".equals(request.getUrl().getHost());
        }

        @Override
        public void onPageStarted(WebView view, String url, android.graphics.Bitmap favicon) {
            if (url != null && url.startsWith("http://127.0.0.1")) {
                lastRequestedUrl = url;
            }
        }

        @Override
        public void onPageFinished(WebView view, String url) {
            if (url != null && url.startsWith("http://127.0.0.1")) {
                showingProblem = false;  // a real page of ours loaded: any earlier problem is over
                loadRetries = 0;
            }
        }

        @Override
        public void onReceivedError(WebView view, WebResourceRequest request, WebResourceError error) {
            if (!request.isForMainFrame() || showingProblem) {
                return;
            }
            final String failed = request.getUrl().toString();
            if (loadRetries < MAX_LOAD_RETRIES && failed.startsWith("http://127.0.0.1")) {
                loadRetries++;
                // Retry the page that failed -- NOT the home page.
                main.postDelayed(() -> waitForServerThenLoad(System.currentTimeMillis(), failed), RETRY_DELAY_MS);
            } else {
                showProblem("The page could not be loaded (" + error.getDescription() + ").", pythonError());
            }
        }
    }

    /**
     * Handles every download link in this app -- not just the Export page's. A plain WebView
     * does nothing on its own with a Content-Disposition: attachment response -- without this,
     * tapping "Regenerate all exports now", any of the Geospatial MRE report/shapefile download
     * buttons, or any future download route added to webapp/app.py would silently do nothing
     * visible. Real bug report: the original version of this listener only recognised the
     * `/export/download/` prefix and assumed the file already sat in this app's own private
     * storage at a guessed path -- true for Module 9's exports, but not for Geospatial MRE's
     * reports/shapefiles (webapp/app.py writes those under a different, per-project directory),
     * so every other download silently did nothing. This version makes no assumption about
     * where webapp/app.py chose to write the file: it re-fetches the exact URL the WebView
     * already resolved (still 127.0.0.1 -- the loopback Flask server this whole app is built
     * around) and streams the response straight into the device's public Downloads folder,
     * which works uniformly for every current and future download route.
     */
    private final class ExportDownloadListener implements DownloadListener {
        @Override
        public void onDownloadStart(String url, String userAgent, String contentDisposition, String mimetype, long contentLength) {
            Uri uri = Uri.parse(url);
            // Defensive, not reachable in practice: AppClient.shouldOverrideUrlLoading already
            // confines every navigation in this WebView to 127.0.0.1, so this listener is never
            // actually invoked for anything else -- but it still never acts on a URL it did not
            // itself expect the shape of.
            if (!"127.0.0.1".equals(uri.getHost())) {
                return;
            }
            String filename = filenameFromContentDisposition(contentDisposition);
            if (filename == null) {
                try {
                    filename = URLDecoder.decode(uri.getLastPathSegment(), "UTF-8");
                } catch (Exception e) {
                    Toast.makeText(MainActivity.this, "Could not work out which file to save.", Toast.LENGTH_LONG).show();
                    return;
                }
            }
            if (TextUtils.isEmpty(filename) || filename.contains("/") || filename.contains("..")) {
                Toast.makeText(MainActivity.this, "Refused to save an unexpected file name.", Toast.LENGTH_LONG).show();
                return;
            }
            saveUrlToDownloads(url, filename, mimetype);
        }
    }

    /** Pulls the real filename out of a Content-Disposition header (e.g.
     * `attachment; filename="TGT1.xlsx"`) when the server sent one -- every download route in
     * webapp/app.py does, via Flask's own `send_from_directory(..., as_attachment=True)` -- which
     * is the actual intended filename, unlike the last URL path segment (right for
     * `/export/download/<filename>`, but wrong for a route like `/mre-targets/<id>/report.xlsx`,
     * whose own path segment is `report.xlsx` for every target). */
    private static String filenameFromContentDisposition(String contentDisposition) {
        if (TextUtils.isEmpty(contentDisposition)) {
            return null;
        }
        Matcher matcher = CONTENT_DISPOSITION_FILENAME.matcher(contentDisposition);
        return matcher.find() ? matcher.group(1) : null;
    }

    /** Fetches `url` (always our own 127.0.0.1 server) and saves the response body into the
     * device's public Downloads folder as `filename`, requesting the legacy
     * WRITE_EXTERNAL_STORAGE permission first if this is Android 9 (API 28) or below and it has
     * not already been granted. The network fetch never runs on the UI thread. Safe to call
     * again for the same file. */
    private void saveUrlToDownloads(String url, String filename, String mimetype) {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q
                && ContextCompat.checkSelfPermission(this, Manifest.permission.WRITE_EXTERNAL_STORAGE)
                        != PackageManager.PERMISSION_GRANTED) {
            pendingDownload = new PendingDownload(url, filename, mimetype);
            ActivityCompat.requestPermissions(
                    this, new String[]{Manifest.permission.WRITE_EXTERNAL_STORAGE}, WRITE_STORAGE_PERMISSION_REQUEST);
            return;
        }
        new Thread(() -> {
            try {
                fetchAndWriteToDownloads(url, filename, mimetype);
                main.post(() -> Toast.makeText(this, "Saved to Downloads: " + filename, Toast.LENGTH_LONG).show());
            } catch (IOException e) {
                main.post(() -> Toast.makeText(this, "Could not save " + filename + " to Downloads.", Toast.LENGTH_LONG).show());
            }
        }, "download-fetch").start();
    }

    /** The actual GET against our own loopback server, streamed straight into
     * `writeToDownloads` -- never buffered whole into memory first, since a Windows installer
     * bundle or an .apk-sized export could otherwise exhaust a phone's own heap. */
    private void fetchAndWriteToDownloads(String url, String filename, String mimetype) throws IOException {
        HttpURLConnection connection = (HttpURLConnection) new URL(url).openConnection();
        try {
            connection.setRequestMethod("GET");
            connection.connect();
            int status = connection.getResponseCode();
            if (status != HttpURLConnection.HTTP_OK) {
                throw new IOException("server returned HTTP " + status + " for " + url);
            }
            try (InputStream in = connection.getInputStream()) {
                writeToDownloads(in, filename, mimetype);
            }
        } finally {
            connection.disconnect();
        }
    }

    /** Completes the round trip onShowFileChooser above starts: hands whatever the system picker
     * returned (one file, several, or none if the user backed out) back into the WebView via the
     * callback it gave us, using WebChromeClient's own helper to parse the result Intent exactly
     * the way the chooser Intent it built expects. Every path clears pendingFileChooserCallback
     * so a cancelled pick never leaves a stale callback sitting around for next time. */
    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode != FILE_CHOOSER_REQUEST) {
            return;
        }
        ValueCallback<Uri[]> callback = pendingFileChooserCallback;
        pendingFileChooserCallback = null;
        if (callback == null) {
            return;
        }
        Uri[] results = WebChromeClient.FileChooserParams.parseResult(resultCode, data);
        callback.onReceiveValue(results);
    }

    @Override
    public void onRequestPermissionsResult(int requestCode, String[] permissions, int[] grantResults) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults);
        if (requestCode != WRITE_STORAGE_PERMISSION_REQUEST) {
            return;
        }
        PendingDownload download = pendingDownload;
        pendingDownload = null;
        if (download == null) {
            return;
        }
        boolean granted = grantResults.length > 0 && grantResults[0] == PackageManager.PERMISSION_GRANTED;
        if (!granted) {
            Toast.makeText(this, "Cannot save " + download.filename + " to Downloads without that permission.", Toast.LENGTH_LONG).show();
            return;
        }
        new Thread(() -> {
            try {
                fetchAndWriteToDownloads(download.url, download.filename, download.mimeType);
                main.post(() -> Toast.makeText(this, "Saved to Downloads: " + download.filename, Toast.LENGTH_LONG).show());
            } catch (IOException e) {
                main.post(() -> Toast.makeText(this, "Could not save " + download.filename + " to Downloads.", Toast.LENGTH_LONG).show());
            }
        }, "download-fetch").start();
    }

    /** The actual write, once permission (if this OS version needs it) is confirmed granted.
     * Android 10+ (API 29, Q) uses MediaStore.Downloads, which needs no permission at all --
     * scoped storage handles visibility to other apps automatically. Below that, it writes
     * directly into the legacy public Downloads directory and tells the media scanner about it,
     * since there is no MediaStore "pending" mechanism there to do that step automatically. */
    private void writeToDownloads(InputStream in, String filename, String mimetype) throws IOException {
        String resolvedMimeType = resolveMimeType(filename, mimetype);
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            ContentResolver resolver = getContentResolver();
            ContentValues values = new ContentValues();
            values.put(MediaStore.Downloads.DISPLAY_NAME, filename);
            values.put(MediaStore.Downloads.MIME_TYPE, resolvedMimeType);
            values.put(MediaStore.Downloads.IS_PENDING, 1);
            Uri destination = resolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values);
            if (destination == null) {
                throw new IOException("MediaStore refused to create the download entry for " + filename);
            }
            try (OutputStream out = resolver.openOutputStream(destination)) {
                if (out == null) {
                    throw new IOException("MediaStore gave no writable stream for " + filename);
                }
                copyStream(in, out);
            }
            ContentValues done = new ContentValues();
            done.put(MediaStore.Downloads.IS_PENDING, 0);
            resolver.update(destination, done, null, null);
        } else {
            File downloadsDir = Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS);
            if (!downloadsDir.exists() && !downloadsDir.mkdirs()) {
                throw new IOException("Could not create the public Downloads folder");
            }
            File destination = new File(downloadsDir, filename);
            try (OutputStream out = new FileOutputStream(destination)) {
                copyStream(in, out);
            }
            // No MediaStore "pending" step exists pre-Q to make a freshly written file visible to
            // other apps (Files, a USB-connected computer) -- the media scanner is told directly.
            android.media.MediaScannerConnection.scanFile(
                    this, new String[]{destination.getAbsolutePath()}, null, null);
        }
    }

    private static String resolveMimeType(String filename, String mimetype) {
        if (!TextUtils.isEmpty(mimetype) && !"application/octet-stream".equals(mimetype)) {
            return mimetype;
        }
        int dot = filename.lastIndexOf('.');
        String extension = dot >= 0 ? filename.substring(dot + 1) : "";
        String guessed = MimeTypeMap.getSingleton().getMimeTypeFromExtension(extension);
        // Every file this app exports today is .xlsx; MimeTypeMap on some OS versions does not
        // know that extension, so this is the one explicit fallback rather than a guessed-wrong
        // generic type.
        return guessed != null ? guessed : "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet";
    }

    private static void copyStream(InputStream in, OutputStream out) throws IOException {
        byte[] buffer = new byte[8192];
        int read;
        while ((read = in.read(buffer)) != -1) {
            out.write(buffer, 0, read);
        }
    }

    /** Waits for the backend's port to accept connections, then loads `target` (the home page when null). */
    private void waitForServerThenLoad(long startedAt, String target) {
        new Thread(() -> {
            boolean ready = port > 0 && isPortOpen();
            long elapsed = System.currentTimeMillis() - startedAt;
            if (ready) {
                main.post(() -> {
                    showingProblem = false;
                    webView.loadUrl(target != null ? target : homeUrl());
                });
            } else if (elapsed < MAX_WAIT_MS) {
                main.postDelayed(() -> waitForServerThenLoad(startedAt, target), POLL_INTERVAL_MS);
            } else {
                main.post(() -> showProblem(
                        "The backend did not start listening within " + (MAX_WAIT_MS / 1000) + " seconds.", pythonError()));
            }
        }, "backend-wait").start();
    }

    private boolean isPortOpen() {
        try (Socket socket = new Socket()) {
            socket.connect(new InetSocketAddress("127.0.0.1", port), 200);
            return true;
        } catch (IOException e) {
            return false;
        }
    }

    private String pythonError() {
        try {
            return serverBoot == null ? "" : serverBoot.callAttr("last_error").toString();
        } catch (Throwable t) {
            return String.valueOf(t);
        }
    }

    private void showProblem(String headline, String detail) {
        showingProblem = true;
        String body = TextUtils.isEmpty(detail) ? "(no further detail was reported)" : detail;
        String html = "<html><body style='font-family:sans-serif;padding:16px'>"
                + "<h2>The app could not start</h2>"
                + "<p>" + TextUtils.htmlEncode(headline) + "</p>"
                + "<p><a href='http://127.0.0.1:" + Math.max(port, 8765) + "/'>Try again</a> "
                + "(or close the app completely and open it again)</p>"
                + "<p style='color:#555'>Detail, in case you need to report it:</p>"
                + "<pre style='white-space:pre-wrap;font-size:12px;background:#f3f3f3;padding:8px'>"
                + TextUtils.htmlEncode(body) + "</pre></body></html>";
        webView.loadDataWithBaseURL(null, html, "text/html", "utf-8", null);
    }

    private String homeUrl() {
        return "http://127.0.0.1:" + port + "/";
    }

    @Override
    public void onBackPressed() {
        if (webView.canGoBack()) {
            webView.goBack();
        } else {
            super.onBackPressed();
        }
    }
}
