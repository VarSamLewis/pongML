import { serve } from "bun";
import index from "./index.html";
import { join } from "path";

const server = serve({
  routes: {
    "/tfjs_model/*": async (req) => {
      const url = new URL(req.url);
      const filePath = join(import.meta.dir, "..", "ml_deploy", "tfjs_model", url.pathname.replace("/tfjs_model/", ""));
      const file = Bun.file(filePath);

      if (await file.exists()) {
        return new Response(file);
      }
      return new Response("Not found", { status: 404 });
    },

    "/": index,
  },
  
  development: process.env.NODE_ENV !== "production",
});

console.log(`🚀 Server running at ${server.url}`);
