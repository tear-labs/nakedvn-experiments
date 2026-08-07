export default {
  async fetch(request, env) {
    const url = new URL(request.url);

    // The note lived at /__naked-vn/ before publication. Anything shared at the
    // old path keeps working, and citations resolve to one canonical URL.
    if (url.pathname === "/__naked-vn" || url.pathname.startsWith("/__naked-vn/")) {
      url.pathname = url.pathname.replace("/__naked-vn", "/naked-vn");
      return Response.redirect(url.toString(), 301);
    }

    // Bare /naked-vn -> /naked-vn/ so the directory index resolves.
    if (url.pathname === "/naked-vn") {
      url.pathname = "/naked-vn/";
      return Response.redirect(url.toString(), 301);
    }

    return env.ASSETS.fetch(request);
  },
};
