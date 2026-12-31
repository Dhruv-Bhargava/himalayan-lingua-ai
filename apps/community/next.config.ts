import type { NextConfig } from "next";

const api = process.env.HLA_COMMUNITY_API ?? "http://127.0.0.1:8000";
const config: NextConfig = {
  poweredByHeader: false,
  devIndicators: false,
  agentRules: false,
  experimental: { agentUpgrade: false, proxyClientMaxBodySize: "13mb" },
  async rewrites() {
    return [{ source: "/community/api/:path*", destination: `${api}/community/api/:path*` }];
  },
};

export default config;
