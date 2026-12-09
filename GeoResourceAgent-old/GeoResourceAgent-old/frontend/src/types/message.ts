export type Message = {
  id: number | string;
  name?: string;
  type: string;
  content: string;
  pendingAttachments?: { filename: string }[];
};
